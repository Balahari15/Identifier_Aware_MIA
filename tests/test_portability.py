"""Synthetic tests for the mounted-input and resource configuration; no model downloads."""
import json, os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import numpy as np
from common import LANGUAGES
from dataset_io import resolve_local_dataset,rows
from runtime_config import local_identity,token_budget,resolve_config
from submission_io import format_submission
from inference import available_gpus
from run import args_parser,load_configuration

class FakeDataset:
    def __init__(self,records): self.r=records;self.column_names=list(records[0])
    def __len__(self):return len(self.r)
    def __getitem__(self,k):return [r[k] for r in self.r] if isinstance(k,str) else self.r[k]

class TestPortability(unittest.TestCase):
    def test_mounted_dataset_manifest_and_unlabelled_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mapping={}
            for lang in LANGUAGES:
                d=root/lang;d.mkdir();(d/'train.parquet').write_bytes(b'train');(d/'test.parquet').write_bytes(b'test');mapping[lang]={'train':[f'{lang}/train.parquet'],'test':[f'{lang}/test.parquet']}
            m=root/'inputs.json';m.write_text(json.dumps(mapping));cfg={'dataset_id':str(root),'dataset_manifest':str(m),'eval_split':'test','smoke':False}
            a=resolve_local_dataset(cfg);self.assertEqual(a['Python']['validation']['files'],[str(root/'Python'/'test.parquet')]);cfg['dataset_manifest']=None;self.assertEqual(a,resolve_local_dataset(cfg))
            ds=FakeDataset([{'sample_id':'01','content':'x'},{'sample_id':'02','content':'# y'}])
            with patch('dataset_io.load_split',return_value=ds):
                v=list(rows(cfg,'Python','validation'))
                self.assertEqual([r['sample_id'] for r in v],['01','02']);self.assertTrue(all(r['membership'] is None for r in v))
                with self.assertRaises(ValueError):list(rows(cfg,'Python','train'))
            ds=FakeDataset([{'sample_id':'01','content':'x','membership':'member'},{'sample_id':'02','content':'# y','membership':None}])
            with patch('dataset_io.load_split',return_value=ds):self.assertEqual(len(list(rows(cfg,'Python','train'))),1);self.assertEqual(len(list(rows(cfg,'Python','validation'))),2)
    def test_local_identity_uses_content(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'weights';f.write_bytes(b'aa');a=local_identity(td);st=f.stat();f.write_bytes(b'bb');os.utime(f,ns=(st.st_atime_ns,st.st_mtime_ns));self.assertNotEqual(a,local_identity(td))
    def test_context_limit_and_fast_tokenizer(self):
        fake=SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *a,**k:SimpleNamespace(is_encoder_decoder=False,max_position_embeddings=2048)),AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:SimpleNamespace(is_fast=True,model_max_length=10**30)))
        with patch.dict(sys.modules,{'transformers':fake}):
            self.assertEqual(token_budget({'id':'local'},4096),2048);self.assertEqual(token_budget({'id':'local'},1024),1024)
            fake.AutoTokenizer.from_pretrained=lambda *a,**k:SimpleNamespace(is_fast=False,model_max_length=2048)
            with self.assertRaises(ValueError):token_budget({'id':'local'},4096)
    def test_configuration_requires_target(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,{},clear=True):
            args=args_parser().parse_args(['--storage-root',td])
            with self.assertRaisesRegex(ValueError,'target-model'):load_configuration(args)
            args=args_parser().parse_args(['--storage-root',td,'--target-model','mounted-model','--dataset-path','dataset-id'])
            c=load_configuration(args);self.assertEqual(c['classifiers'],['syntax_length_pca']);self.assertFalse(c['online']);self.assertEqual(c['models']['target']['id'],'mounted-model');self.assertTrue((Path(td)/'full'/'cache').is_dir())
            self.assertEqual(os.environ['HF_HUB_OFFLINE'],'1')
    def test_cache_identity_downstream_independent(self):
        import copy
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);dataset=root/'data';dataset.mkdir()
            for l in LANGUAGES:
                d=dataset/l;d.mkdir();(d/'train.parquet').write_bytes(b'train');(d/'validation.parquet').write_bytes(b'eval')
            c=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text());c['dataset_id']=str(dataset);c['output_root']=str(root/'output')
            for k in c['models']:
                d=root/k;d.mkdir();(d/'config.json').write_text('{}');c['models'][k]['id']=str(d)
            with patch('runtime_config.md.version',return_value='1'),patch('runtime_config.token_budget',return_value=4096):
                a=resolve_config(c,False);b=copy.deepcopy(c);b['dnn']['lr']=.002;b['cpu_threads']=4;b['classifiers']=['syntax_only','syntax_length_pca'];b=resolve_config(b,False)
                self.assertEqual(a['extraction_signature'],b['extraction_signature']);self.assertEqual(a['feature_signature'],b['feature_signature'])
                (root/'target'/'config.json').write_text('{"new":1}');c2=resolve_config(c,False);self.assertNotEqual(a['extraction_signature'],c2['extraction_signature'])
    def test_submission_template(self):
        pred=pd.DataFrame({'sample_id':['01','02'],'language':['Go','Rust'],'membership_score':[.1,.9]})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'sample.csv';pd.DataFrame({'sample_id':['02','01'],'score':[0.,0.]}).to_csv(p,index=False)
            cfg={'sample_submission':str(p),'score_column':'score','smoke':False}
            got=format_submission(pred,cfg);self.assertEqual(list(got.columns),['sample_id','score']);self.assertEqual(got.sample_id.tolist(),['02','01']);self.assertEqual(got.score.tolist(),[.9,.1])
            with self.assertRaises(ValueError):format_submission(pred.iloc[:1],cfg)
        self.assertEqual(list(format_submission(pred,{}).columns),list(pred.columns))
    def test_scheduler_gpu_visibility(self):
        fake=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1))
        with patch.dict(sys.modules,{'torch':fake}),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-123456'}):
            self.assertEqual(available_gpus({}),[0]);self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'GPU-123456')

if __name__=='__main__':unittest.main()
