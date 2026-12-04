"""CPU-only unit/integration checks; no Hugging Face model or GPU required."""
import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from common import *
from preprocessing import uncomment_with_map,parse_recover,prepare_row
from feature_extraction import TokenLoss,syntax_row,length_row,eligibility
from inference import forward
from classifier import Preprocessor,fit_dnn,predict,validate_submission,metrics
from pca_activation import Projection,folds,stratified_selection_split,training_split,build_pca


def record(text,offsets,losses):
    return {'text_sha256':sha(text),'offsets':[{'start':a,'end':b} for a,b in offsets],'losses':losses}

class FakeNode:
    def __init__(self,type,a,b,named=True,children=(),error=False):
        self.type=type;self.start_byte=a;self.end_byte=b;self.is_named=named;self.children=list(children);self.parent=None;self.child_count=len(children);self.has_error=error;self.is_missing=False
        for c in children:c.parent=self
    def child_by_field_name(self,name):return None
class FakeParser:
    def parse(self,buf):
        if buf.startswith(b'#'):
            nodes=[FakeNode('comment',0,len(buf))]
        else:
            nodes=[FakeNode('identifier',0,1)] if buf.startswith(b'x') else []
        return SimpleNamespace(root_node=FakeNode('module',0,len(buf),children=nodes))
class FakeTokenizer:
    def __call__(self,text,**kw):
        n=min(len(text),kw.get('max_length',len(text)));return {'input_ids':[ord(c) for c in text[:n]],'offset_mapping':[(i,i+1) for i in range(n)]}

class TestPipeline(unittest.TestCase):
    def test_feature_dimensions(self):
        self.assertEqual(len(SYNTAX),20);self.assertEqual(len(LENGTH),20);self.assertEqual([len(x) for x in FEATURES.values()],[25,25,45,46]);self.assertEqual(WEIGHTS,{'Go':'linear','Java':'uniform','Python':'uniform','Ruby':'linear','Rust':'linear'})
    def test_recovery_provenance(self):
        for source,lang,expected in [('// int x;\n// x++;','Java','int x;\nx++;'),('//! café','Rust','café'),('/*\n * int x;\n */','Go','\n int x;\n '),('# x = 1\n#   x','Python','x = 1\n  x'),('# x','Ruby','x'),('=begin\nx\n=end','Ruby','x\n')]:
            b=source.encode();spans=[]
            if source.startswith(('//','#')):
                p=0
                for line in b.splitlines(keepends=True):spans.append((p,p+len(line.rstrip(b'\n'))));p+=len(line)
            else:spans=[(0,len(b))]
            changed,m=uncomment_with_map(b,spans,lang);self.assertEqual(changed,expected);self.assertEqual(bytes(b[i] for i in m),changed.encode())
        nodes,log,rec=parse_recover('# x','Python',FakeParser());self.assertEqual(log['before_occurrences'],0);self.assertEqual(nodes[0][:2],(2,3));self.assertEqual(rec['recovery_status'],'recovered');self.assertEqual(rec['recovered_spans'][0]['identifier'],'x')
        _,_,r=parse_recover('x','Python',FakeParser());self.assertFalse(r['attempted'])
    def test_original_target_ids_and_recovery(self):
        row=dict(sample_id='1',language='Python',split='validation',membership=None,content='# x')
        p,a,r=prepare_row(row,FakeTokenizer(),FakeParser(),{'max_tokens':3});self.assertEqual(p['token_ids'],[35,32,120]);self.assertEqual(p['text'],'# x');self.assertEqual(p['syntax_spans'][0]['start'],2);self.assertEqual(p['length_spans'][0]['name'],'x')
    def test_token_alignment_and_byte_loss(self):
        text='a éé x';tl=TokenLoss(text,record(text,[(0,1),(1,4),(4,6)],[None,5.,2.]));self.assertAlmostEqual(tl.token_mean(2,6),5.);self.assertAlmostEqual(tl.bytes_loss([(2,6)],True)[0],1.);self.assertTrue(np.isnan(tl.token_mean(0,1)))
        # Two BPE tokens sharing a Unicode offset: mass sums, covered bytes counted once.
        t=TokenLoss('é',record('é',[(0,1),(0,1)],[2.,4.]));self.assertAlmostEqual(t.bytes_loss([(0,2)],True)[0],3.);self.assertAlmostEqual(t.token_mean(0,2),3.)
    def test_syntax_and_length(self):
        t='x xx x';rec=record(t,[(0,1),(1,2),(2,4),(4,5),(5,6)],[2.,1.,6.,1.,4.]);tl=TokenLoss(t,rec)
        p={'language':'Go','syntax_spans':[{'name':'x','category':'variable_name','start':0,'end':1},{'name':'x','category':'variable_name','start':5,'end':6},{'name':'xx','category':'variable_name','start':2,'end':4}],'length_spans':[{'name':'x','start':0,'end':1},{'name':'xx','start':2,'end':4}],'comment_spans':[]}
        r=syntax_row(p,tl);self.assertEqual(r['count_variable_name_first'],2);self.assertEqual(r['syntax_variable_name_first_50'],6.);self.assertEqual(r['syntax_variable_name_first_100'],4.);self.assertEqual(r['syntax_variable_name_mean_100'],4.5);self.assertTrue(np.isnan(r['syntax_parameter_first_50']))
        v=length_row(p,[tl,tl,tl]);self.assertEqual(set(v),set(LENGTH));self.assertAlmostEqual(v['length_q1_target'],2.);self.assertAlmostEqual(v['length_q2_target'],3.);self.assertEqual(v['length_q1_general_diff'],0.);self.assertTrue(np.isnan(v['length_q4_target']))
    def test_eligibility_and_imputation(self):
        raw=pd.DataFrame({'language':['Python']*5,'split':['train']*4+['validation']})
        for c in CATEGORIES:
            for v in ['first','mean']:
                raw[f'count_{c}_{v}']=[0,1,3,5,2] if c=='parameter' else 0
                for k in [50,100]:raw[f'syntax_{c}_{v}_{k}']=[np.nan,1.,2.,3.,100.]
        out,med=eligibility(raw,np.arange(4));t=med[(med.language=='Python')&(med.category=='parameter')&(med.variant=='first')].iloc[0];self.assertEqual(t.median_positive,3.);self.assertTrue(np.isnan(out.loc[4,'syntax_parameter_first_50']));self.assertFalse(np.isnan(out.loc[2,'syntax_parameter_first_50']))
        pre=Preprocessor(['syntax_parameter_first_50']).fit(out,np.arange(4));self.assertAlmostEqual(pre.medians.iloc[0],2.5);self.assertAlmostEqual(pre.transform(out)[4,0],0.)
    def test_forward_alignment(self):
        import torch
        class Dummy(torch.nn.Module):
            def forward(self,input_ids,**kw):
                n=input_ids.shape[1];h=torch.arange(n*3).reshape(1,n,3).float();return SimpleNamespace(logits=torch.zeros(1,n,8),hidden_states=(h,h+1,h+2))
        loss,h=forward(Dummy(),[1,2,3],'cpu',True);self.assertIsNone(loss[0]);self.assertAlmostEqual(loss[1],np.log(8),places=6);self.assertEqual(h.shape,(2,6));self.assertTrue(np.allclose(h[0,:3],[4,5,6]))
    def test_pca_fold_search_and_resume(self):
        from unittest.mock import patch
        rng=np.random.default_rng(42);rows=[]
        for lang in LANGUAGES:
            for i,label in enumerate(['member','non-member']*25+['member','non-member',None]*3):
                rows.append(dict(sample_id=f'{lang}-{i}',language=lang,split='train' if i<50 else 'validation',membership=label))
        meta=pd.DataFrame(rows);n=len(meta)
        cfg={'seed':42,'outer_folds':5,'pca_C':.1,'pca_variance':[.8,.9,.95,.99],'dnn':{'holdout':.15},'cpu_threads':1}
        dev,hold=training_split(meta,cfg);y=labels(meta)
        self.assertFalse(set(dev)&set(hold));self.assertTrue(meta.iloc[dev].split.eq('train').all())
        for lang in LANGUAGES:
            ix=dev[meta.iloc[dev].language.eq(lang).to_numpy()]
            fit,test=stratified_selection_split(ix,y,cfg['seed']);self.assertFalse(set(fit)&set(test));self.assertEqual(set(fit)|set(test),set(ix))
            fs=folds(ix,y,5,cfg['seed']);self.assertEqual(len(fs),5);self.assertEqual(sorted(np.concatenate([b for a,b in fs]).tolist()),sorted(ix.tolist()))
            for a,b in fs:self.assertFalse(set(a)&set(b));self.assertFalse(set(a)&set(hold))
        x=rng.normal(size=(n,6));x[:,0]+=2*y;x[-1,:]=np.nan
        class Store:
            shape=(2,6)
            def __init__(self,cache,m,lang):self.x=x[m.global_index.to_numpy()]
            def layer(self,i):return self.x if i==0 else self.x[:,::-1].copy()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);report=root/'reports';report.mkdir();cache=root/'cache';cache.mkdir()
            with patch('pandas.read_parquet',return_value=meta.copy()),patch('pca_activation.LayerStore',Store),patch('common.frame_write'):
                p=build_pca(cfg,cache,report,backend='cpu');stats=pd.read_csv(report/'pca_cache_reuse.csv');self.assertEqual(stats.fresh_layers.sum(),10)
                p2=build_pca(cfg,cache,report,backend='cpu');stats=pd.read_csv(report/'pca_cache_reuse.csv');self.assertEqual(stats.resumed_layers.sum(),10);self.assertTrue(np.allclose(p.pca_score,p2.pca_score))
            self.assertEqual(len(p),n);self.assertTrue(p.pca_score.between(0,1).all());self.assertEqual(len(pd.read_csv(report/'pca_configuration.csv')),35)
        # Missing activations fall back to the training membership prior, as before.
        z=x[:50].copy();z[-1,:]=np.nan;proj=Projection(z,y[:50],np.arange(40));pred,k,_=proj.predict(y[:50],.95,.1,z,np.arange(40,50));self.assertTrue(np.isfinite(pred).all());self.assertGreaterEqual(k,1);self.assertEqual(pred[-1],.5)

    def test_dnn_and_submission(self):
        import torch
        torch.set_num_threads(1);rng=np.random.default_rng(1);x=rng.normal(size=(40,25)).astype(np.float32);y=(x[:,0]>0).astype(int);cfg={'seed':1,'dnn':{'dropout':.15,'lr':.001,'weight_decay':.001,'batch_size':8,'max_epochs':3,'patience':2}}
        _,epoch,h=fit_dnn(x,y,np.arange(30),np.arange(30,40),cfg,'cpu');self.assertGreaterEqual(epoch,1);m,_,_=fit_dnn(x,y,np.arange(40),None,cfg,'cpu',epochs=epoch);p=predict(m,x,'cpu');self.assertTrue(((p>=0)&(p<=1)).all());self.assertIn('auroc',metrics(y,p))
        sub=pd.DataFrame({'sample_id':['01','02'],'language':['Go','Rust'],'membership_score':[.25,.75]});validate_submission(sub,sub,{'smoke':True,'expected_validation_rows':5000})
        with self.assertRaises(ValueError):validate_submission(sub.iloc[:1],sub,{'smoke':True,'expected_validation_rows':5000})
    def test_four_pooled_models_in_memory(self):
        from unittest.mock import patch
        from classifier import train_all
        rng=np.random.default_rng(42);rows=[]
        for lang in LANGUAGES:
            for i,label in enumerate(['member','non-member']*10+['member','non-member',None]):
                r={'sample_id':f'{lang}-{i}','language':lang,'split':'train' if i<20 else 'validation','membership':label}
                for c in CATEGORIES:
                    for v in ['first','mean']:r[f'count_{c}_{v}']=i%6
                r.update({c:float(rng.random()) if i%6 else np.nan for c in SYNTAX+LENGTH});r.update({f'language_{l}':float(l==lang) for l in LANGUAGES});rows.append(r)
        raw=pd.DataFrame(rows);scores=raw[KEY].copy();scores['pca_score']=rng.random(len(raw));cfg={'seed':42,'cpu_threads':1,'smoke':True,'expected_validation_rows':5000,'dnn':{'dropout':.15,'lr':.001,'weight_decay':.001,'batch_size':32,'max_epochs':2,'patience':1,'holdout':.15}}
        dev,hold=training_split(raw,cfg);role=raw[KEY].copy();role['training_role']='validation';role.loc[dev,'training_role']='development';role.loc[hold,'training_role']='epoch_holdout'
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);report=run/'reports';report.mkdir();cache=run/'cache';read={str(cache/'features'/'raw_features.parquet'):raw,str(report/'pca_scores.parquet'):scores,str(report/'dnn_split.parquet'):role}
            with patch('pandas.read_parquet',side_effect=lambda p,*a,**k:read[str(p)].copy()),patch('classifier.frame_write'):
                train_all(cfg,cache,report,run)
            self.assertEqual(len(list((run/'submissions').glob('*.csv'))),4)
            for p in (run/'submissions').glob('*.csv'):
                d=pd.read_csv(p,dtype={'sample_id':str});self.assertEqual(len(d),15);self.assertEqual(d.membership_score.isna().sum(),0)
            d=pd.read_csv(report/'validation_comparison.csv');self.assertEqual(len(d),24);self.assertTrue(d[d.scope.eq('pooled')].n_labeled.eq(10).all())
            baseline=pd.read_csv(run/'submissions'/'syntax_length_pca.csv',dtype={'sample_id':str})
            run2=run/'combined_only';report2=run2/'reports';report2.mkdir(parents=True)
            read[str(report2/'pca_scores.parquet')]=scores;read[str(report2/'dnn_split.parquet')]=role
            cfg['classifiers']=['syntax_length_pca']
            with patch('pandas.read_parquet',side_effect=lambda p,*a,**k:read[str(p)].copy()),patch('classifier.frame_write'):
                train_all(cfg,cache,report2,run2)
            self.assertEqual([p.name for p in (run2/'submissions').glob('*.csv')],['syntax_length_pca.csv'])
            pd.testing.assert_frame_equal(baseline,pd.read_csv(run2/'submissions'/'syntax_length_pca.csv',dtype={'sample_id':str}))
    def test_resource_report(self):
        from unittest.mock import patch
        from resources import Monitor
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);report=root/'run'/'reports';report.mkdir(parents=True);cache=root/'cache';cache.mkdir()
            with patch('resources.gpu_snapshot',return_value=([],[])):
                m=Monitor(report,cache,{'resource_sample_seconds':.01})
                with m.stage('synthetic'):(cache/'x').write_bytes(b'123')
                m.finish('success')
            self.assertEqual(read_json(report/'runtime_summary.json')['cache_bytes'],3);self.assertEqual(pd.read_csv(report/'resource_usage.csv').cache_growth_bytes.iloc[0],3)
if __name__=='__main__':unittest.main()
