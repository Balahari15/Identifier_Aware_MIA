"""Disjoint per-character syntax labels from Tree-sitter.

Assignments are conservative approximations across five grammars. Every
character has exactly one label, including whitespace and punctuation.
"""
from __future__ import annotations
from reference.analyze import load_parsers, IDENTIFIER_NODE_TYPES, _identifier_category

CATEGORIES = (
    'function_definition', 'function_call', 'variable_name', 'parameter',
    'other_identifier', 'keyword', 'string_literal', 'numeric_literal',
    'operator', 'comment', 'other_syntax'
)
KEYWORDS = {
    'Go': set('break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var'.split()),
    'Java': set('abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while record var yield sealed permits'.split()),
    'Python': set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split()),
    'Ruby': set('BEGIN END alias and begin break case class def defined? do else elsif end ensure false for if in module next nil not or redo rescue retry return self super then true undef unless until when while yield'.split()),
    'Rust': set('as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while'.split())
}
OPERATORS = set('+-*/%=!<>|&^~?:.@')


def classify_identifier(node, language):
    parent = node.parent
    if parent is not None:
        t = parent.type
        if t in {'call_expression', 'call', 'method_invocation', 'invocation_expression',
                 'command', 'command_call', 'method_call', 'scoped_call_expression'}:
            return 'function_call'
    kind = _identifier_category(node, language)
    return {'function_name': 'function_definition',
            'variable_name': 'variable_name', 'parameter': 'parameter',
            'other_identifier': 'other_identifier'}.get(kind, 'other_identifier')


def _leaf_label(node, source_bytes, language):
    typ = node.type
    lineage = []
    p = node
    while p is not None:
        lineage.append(p.type)
        p = p.parent
    if any('comment' in t for t in lineage): return 'comment'
    if any(t in {'string', 'string_literal', 'raw_string_literal', 'interpreted_string_literal',
                 'string_content', 'string_fragment', 'template_string', 'character_literal',
                 'char_literal', 'heredoc_body', 'raw_string', 'symbol'} for t in lineage):
        return 'string_literal'
    if any(('number' in t or 'integer' in t or 'float' in t) for t in lineage):
        return 'numeric_literal'
    if typ in IDENTIFIER_NODE_TYPES[language]: return classify_identifier(node,language)
    token = source_bytes[node.start_byte:node.end_byte].decode('utf-8',errors='replace')
    if token in KEYWORDS[language]: return 'keyword'
    if typ in {'keyword', 'boolean'}: return 'keyword'
    if token and all(ch in OPERATORS for ch in token): return 'operator'
    return 'other_syntax'


def byte_categories(text, language, parser):
    """Return one category per UTF-8 source byte (Tree-sitter uses byte offsets)."""
    buf = text.encode('utf-8')
    labels = ['other_syntax'] * len(buf)
    root = parser.parse(buf).root_node
    stack = [root]
    while stack:
        node = stack.pop()
        if node.child_count:
            stack.extend(reversed(node.children))
        else:
            if node.end_byte > node.start_byte:
                cat = _leaf_label(node,buf,language)
                labels[node.start_byte:node.end_byte] = [cat]*(node.end_byte-node.start_byte)
    return labels, root.has_error


def char_to_byte_map(text):
    offsets = [0]
    for ch in text: offsets.append(offsets[-1]+len(ch.encode('utf-8')))
    return offsets
