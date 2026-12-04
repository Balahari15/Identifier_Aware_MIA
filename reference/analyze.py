#!/usr/bin/env python3
"""Find each AST identifier's first lexical occurrence in StarCoder2 input."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol

import pandas as pd
from tqdm.auto import tqdm


DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
MODEL_ID = "bigcode/starcoder2-3b"
LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")
DEFAULT_MAX_LENGTH = 4096
DEFAULT_SPLIT = "train"
DEFAULT_OUTPUT_DIR = Path("first_occurrence_identifier_analysis/outputs_4096")
DEFAULT_TOKEN_ARTIFACTS_DIR = Path("artifacts/token_logprobs/full")

GRAMMAR_MODULES = {
    "Go": "tree_sitter_go",
    "Java": "tree_sitter_java",
    "Python": "tree_sitter_python",
    "Ruby": "tree_sitter_ruby",
    "Rust": "tree_sitter_rust",
}
IDENTIFIER_NODE_TYPES = {
    "Go": {"identifier", "field_identifier", "type_identifier", "package_identifier"},
    "Java": {"identifier"},
    "Python": {"identifier"},
    "Ruby": {
        "identifier",
        "constant",
        "instance_variable",
        "class_variable",
        "global_variable",
    },
    "Rust": {"identifier"},
}
FUNCTION_NODES = {
    "Go": {"function_declaration", "method_declaration"},
    "Java": {"method_declaration", "constructor_declaration"},
    "Python": {"function_definition"},
    "Ruby": {"method", "singleton_method"},
    "Rust": {"function_item"},
}
VARIABLE_NODES = {
    "Go": {
        "var_spec",
        "short_var_declaration",
        "parameter_declaration",
        "range_clause",
        "receiver",
    },
    "Java": {
        "variable_declarator",
        "formal_parameter",
        "spread_parameter",
        "catch_formal_parameter",
    },
    "Python": {
        "assignment",
        "named_expression",
        "for_statement",
        "default_parameter",
        "typed_parameter",
        "typed_default_parameter",
    },
    "Ruby": {
        "assignment",
        "method_parameter",
        "block_parameter",
        "optional_parameter",
        "rest_parameter",
        "keyword_parameter",
    },
    "Rust": {"let_declaration", "parameter", "self_parameter"},
}
PARAMETER_CONTAINER_NODES = {
    "Go": {"parameter_list"},
    "Java": {"formal_parameters"},
    "Python": {"parameters", "lambda_parameters"},
    "Ruby": {"method_parameters", "block_parameters"},
    "Rust": {"parameters"},
}
PARAMETER_FIELD_CONTAINERS = {
    "Java": {"lambda_expression": "parameters"},
}
PARAMETER_DECLARATION_NODES = {
    "Go": {"parameter_declaration", "receiver"},
    "Java": {"formal_parameter", "spread_parameter", "catch_formal_parameter"},
    "Python": {"default_parameter", "typed_parameter", "typed_default_parameter"},
    "Ruby": {
        "method_parameter",
        "block_parameter",
        "optional_parameter",
        "rest_parameter",
        "keyword_parameter",
    },
    "Rust": {"parameter", "self_parameter"},
}
CATEGORY_PRIORITY = (
    "function_name",
    "parameter",
    "variable_name",
    "other_identifier",
)
OUTPUT_FILENAMES = (
    "first_occurrence_identifiers.parquet",
    "sample_summary.parquet",
    "analysis_summary.json",
)


class Tokenizer(Protocol):
    def __call__(self, text: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class Sample:
    sample_id: Any
    language: str
    membership: str | None
    content: str
    split: str = DEFAULT_SPLIT


@dataclass(frozen=True)
class VerifiedModelInput:
    text: str
    token_count: int
    token_sha256: str
    decoded_text_matches: bool


@dataclass(frozen=True)
class InputVerification:
    status: str
    reason: str | None
    model_input: VerifiedModelInput | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze first lexical identifier occurrences in tokenizer-truncated "
            "StarCoder2 input."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the three output files.",
    )
    parser.add_argument(
        "--token-artifacts-dir",
        type=Path,
        default=DEFAULT_TOKEN_ARTIFACTS_DIR,
        help=(
            "Root containing per-language log-probability extraction shards "
            "(default: artifacts/token_logprobs/full)."
        ),
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "both"),
        default=DEFAULT_SPLIT,
        help="Dataset split to analyze (default: train, matching identifier_ast_analysis).",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=None,
        help="Analyze the first N dataset rows per language and split.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Match the saved StarCoder2 token limit (default: 4096).",
    )
    args = parser.parse_args()
    if args.sample_limit is not None and args.sample_limit < 1:
        parser.error("--sample-limit must be positive.")
    if args.max_length < 1:
        parser.error("--max-length must be positive.")
    return args


def load_parsers() -> dict[str, Any]:
    try:
        import tree_sitter
    except ImportError as exc:
        raise RuntimeError(
            "Tree-sitter is required; install the repository requirements."
        ) from exc

    parsers = {}
    for language, module_name in GRAMMAR_MODULES.items():
        try:
            grammar = importlib.import_module(module_name)
        except ImportError as exc:
            raise RuntimeError(
                f"The {language} Tree-sitter grammar ({module_name}) is required."
            ) from exc
        parsers[language] = tree_sitter.Parser(
            tree_sitter.Language(grammar.language())
        )
    return parsers


def prepare_model_input(
    source: str, tokenizer: Tokenizer, max_length: int
) -> str:
    """Map the retained token IDs back to their exact source-text span."""
    if getattr(tokenizer, "is_fast", True) is False:
        raise ValueError(
            "A fast tokenizer with offset mappings is required for exact character offsets."
        )
    encoded = tokenizer(
        source,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    token_ids = encoded["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        raise ValueError("Expected unbatched tokenizer input IDs.")
    token_ids = list(token_ids)
    offset_mapping = encoded.get("offset_mapping")
    if offset_mapping is None:
        raise ValueError(
            "Tokenizer did not return offset_mapping; exact character offsets "
            "cannot be guaranteed."
        )
    if hasattr(offset_mapping, "tolist"):
        offset_mapping = offset_mapping.tolist()
    if len(offset_mapping) != len(token_ids):
        raise ValueError("Tokenizer ID and offset counts do not match.")
    if not token_ids:
        return ""

    active_offsets = []
    for pair in offset_mapping:
        start, end = pair
        if not (0 <= start <= end <= len(source)):
            raise ValueError(f"Tokenizer returned an invalid source offset: {pair!r}")
        if start != end:
            active_offsets.append((start, end))
    if not active_offsets:
        raise ValueError(
            "Tokenizer returned token IDs without usable source offsets."
        )
    return source[active_offsets[0][0] : active_offsets[-1][1]]


def token_sequence_sha256(token_ids: list[int]) -> str:
    serialized_ids = json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized_ids).hexdigest()


def _normalize_token_offsets(raw_offsets: Any) -> list[tuple[int, int]]:
    offsets = []
    for raw_offset in raw_offsets:
        if isinstance(raw_offset, dict):
            start, end = raw_offset["start"], raw_offset["end"]
        else:
            start, end = raw_offset
        offsets.append((int(start), int(end)))
    return offsets


def verify_saved_token_record(
    sample: Sample,
    record: dict[str, Any] | None,
    tokenizer: Tokenizer,
    max_length: int,
) -> InputVerification:
    if record is None:
        return InputVerification("unverifiable", "missing_saved_token_record", None)

    try:
        saved_ids = [int(token_id) for token_id in record["token_ids"]]
        saved_offsets = _normalize_token_offsets(record["token_offsets"])
        saved_hash = str(record["token_sha256"])
        saved_token_count = int(record["n_tokens"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return InputVerification(
            "unverifiable", f"malformed_saved_token_record:{type(exc).__name__}", None
        )

    if not saved_ids or saved_token_count != len(saved_ids):
        return InputVerification("mismatched", "saved_token_count_mismatch", None)
    if len(saved_offsets) != len(saved_ids):
        return InputVerification("mismatched", "saved_offset_count_mismatch", None)
    if token_sequence_sha256(saved_ids) != saved_hash:
        return InputVerification("mismatched", "saved_token_hash_mismatch", None)

    encoding = tokenizer(
        sample.content,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    current_ids = [int(token_id) for token_id in encoding["input_ids"]]
    current_offsets = _normalize_token_offsets(encoding["offset_mapping"])
    if current_ids != saved_ids:
        return InputVerification("mismatched", "token_ids_differ_from_saved", None)
    if current_offsets != saved_offsets:
        return InputVerification("mismatched", "token_offsets_differ_from_saved", None)

    previous_start = previous_end = 0
    active_offsets = []
    for start, end in saved_offsets:
        if not (0 <= start <= end <= len(sample.content)):
            return InputVerification("mismatched", "token_offset_out_of_bounds", None)
        if start < previous_start or end < previous_end:
            return InputVerification("mismatched", "token_offsets_not_monotonic", None)
        previous_start, previous_end = start, end
        if start != end:
            active_offsets.append((start, end))
    if not active_offsets:
        return InputVerification("unverifiable", "no_source_offsets_for_tokens", None)

    model_input = sample.content[active_offsets[0][0] : active_offsets[-1][1]]
    decoded_text = tokenizer.decode(
        saved_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return InputVerification(
        "matched",
        None,
        VerifiedModelInput(
            text=model_input,
            token_count=len(saved_ids),
            token_sha256=saved_hash,
            decoded_text_matches=decoded_text == model_input,
        ),
    )


def _unicode_category(character: str) -> str:
    return unicodedata.category(character)


def _is_identifier_start(character: str, language: str) -> bool:
    if character == "_":
        return True
    category = _unicode_category(character)
    if language == "Go":
        return category.startswith("L")
    if language == "Java":
        return category.startswith("L") or category in {"Nl", "Sc", "Pc"}
    return character.isidentifier()


def _is_identifier_continue(character: str, language: str) -> bool:
    if _is_identifier_start(character, language):
        return True
    category = _unicode_category(character)
    if language == "Go":
        return category == "Nd"
    if language == "Java":
        return category in {"Mn", "Mc", "Nd", "Nl", "Pc", "Cf"}
    if language in {"Python", "Ruby", "Rust"}:
        return ("A" + character).isidentifier()
    return False


def _has_identifier_boundary(source: str, start: int, language: str) -> bool:
    if start == 0:
        return True
    previous = source[start - 1]
    if _is_identifier_continue(previous, language):
        return False
    if language == "Ruby" and previous in "@$":
        return False
    if language == "Rust" and previous == "#" and start >= 2 and source[start - 2] == "r":
        return False
    if language == "Rust" and previous == "'":
        return False
    return True


def iter_lexical_identifiers(source: str, language: str):
    """Yield complete source-spelled identifier tokens, including in trivia/literals."""
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    index = 0
    while index < len(source):
        start = index

        if language == "Ruby" and source[index] in "@$":
            prefix_end = index + 1
            if source[index] == "@" and source.startswith("@@", index):
                prefix_end += 1
            if prefix_end < len(source) and _is_identifier_start(
                source[prefix_end], language
            ):
                if _has_identifier_boundary(source, start, language):
                    end = prefix_end + 1
                    while end < len(source) and _is_identifier_continue(
                        source[end], language
                    ):
                        end += 1
                    if source[start] == "$" and end == prefix_end + 1:
                        pass
                    else:
                        while end < len(source) and source[end] in "!?=":
                            end += 1
                        yield source[start:end], start, end
                        index = end
                        continue
            elif source[index] == "$" and prefix_end < len(source):
                if _has_identifier_boundary(source, start, language):
                    end = prefix_end + 1
                    if (
                        source[index + 1] == "-"
                        and end < len(source)
                        and _is_identifier_start(source[end], language)
                    ):
                        end += 1
                    yield source[start:end], start, end
                    index = end
                    continue

        raw_rust_identifier = (
            language == "Rust"
            and source.startswith("r#", index)
            and index + 2 < len(source)
            and _is_identifier_start(source[index + 2], language)
        )
        if raw_rust_identifier:
            if _has_identifier_boundary(source, start, language):
                end = index + 3
                while end < len(source) and _is_identifier_continue(
                    source[end], language
                ):
                    end += 1
                yield source[start:end], start, end
                index = end
                continue

        if (
            _is_identifier_start(source[index], language)
            and _has_identifier_boundary(source, start, language)
        ):
            end = index + 1
            while end < len(source) and _is_identifier_continue(source[end], language):
                end += 1
            if language == "Ruby":
                while end < len(source) and source[end] in "!?=":
                    end += 1
            yield source[start:end], start, end
            index = end
            continue
        index += 1


def _character_to_byte_offsets(source: str) -> list[int]:
    offsets = [0]
    for character in source:
        offsets.append(offsets[-1] + len(character.encode("utf-8")))
    return offsets


def _byte_to_character_offsets(source: str) -> list[int]:
    offsets = [0] * (len(source.encode("utf-8")) + 1)
    byte_position = 0
    for character_position, character in enumerate(source):
        next_byte_position = byte_position + len(character.encode("utf-8"))
        for offset in range(byte_position, next_byte_position):
            offsets[offset] = character_position
        byte_position = next_byte_position
        offsets[byte_position] = character_position + 1
    return offsets


def _contains_range(parent: Any, child: Any) -> bool:
    return (
        parent.start_byte <= child.start_byte
        and child.end_byte <= parent.end_byte
    )


def _is_parameter_binding(node: Any, language: str) -> bool:
    parent = node.parent
    if parent is None:
        return False
    if parent.type in PARAMETER_CONTAINER_NODES[language]:
        return True
    parameter_field = PARAMETER_FIELD_CONTAINERS.get(language, {}).get(parent.type)
    if parameter_field is not None:
        parameter_node = parent.child_by_field_name(parameter_field)
        if parameter_node is not None and _contains_range(parameter_node, node):
            return True

    current = node
    while current.parent is not None:
        ancestor = current.parent
        if ancestor.type in PARAMETER_DECLARATION_NODES[language]:
            name_node = ancestor.child_by_field_name("name")
            if name_node is not None and _contains_range(name_node, node):
                return True
            pattern_node = ancestor.child_by_field_name("pattern")
            if pattern_node is not None and _contains_range(pattern_node, node):
                return True
            return False
        if ancestor.type in FUNCTION_NODES[language]:
            return False
        current = ancestor
    return False


def _identifier_category(node: Any, language: str) -> str:
    parent_type = node.parent.type if node.parent is not None else ""
    if parent_type in FUNCTION_NODES[language]:
        return "function_name"
    if _is_parameter_binding(node, language):
        return "parameter"
    if node.type in {"type_identifier", "package_identifier", "constant"}:
        return "other_identifier"
    if parent_type in VARIABLE_NODES[language]:
        return "variable_name"
    return "variable_name"


def _source_for_position(
    start_byte: int, comment_ranges: list[tuple[int, int]], string_ranges: list[tuple[int, int]]
) -> str:
    if any(start <= start_byte < end for start, end in comment_ranges):
        return "comment"
    if any(start <= start_byte < end for start, end in string_ranges):
        return "string"
    return "code"


def analyze_model_input(
    sample: Sample, model_input: str, parser: Any
) -> list[dict[str, Any]]:
    source_bytes = model_input.encode("utf-8")
    tree = parser.parse(source_bytes)
    character_to_byte = _character_to_byte_offsets(model_input)
    byte_to_character = _byte_to_character_offsets(model_input)
    identifier_categories: dict[str, set[str]] = defaultdict(set)
    ast_occurrence_counts: dict[str, int] = defaultdict(int)
    comment_ranges: list[tuple[int, int]] = []
    string_ranges: list[tuple[int, int]] = []
    lexical_offsets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lexical_names_by_span = {}
    for identifier, start, end in iter_lexical_identifiers(
        model_input, sample.language
    ):
        lexical_offsets[identifier].append((start, end))
        lexical_names_by_span[(start, end)] = identifier

    node_stack = [tree.root_node]
    while node_stack:
        node = node_stack.pop()
        if "comment" in node.type:
            comment_ranges.append((node.start_byte, node.end_byte))
        if (
            "string" in node.type
            or node.type in {"char_literal", "rune_literal"}
        ):
            string_ranges.append((node.start_byte, node.end_byte))
        if node.type in IDENTIFIER_NODE_TYPES[sample.language]:
            identifier = source_bytes[node.start_byte : node.end_byte].decode("utf-8")
            char_span = (
                byte_to_character[node.start_byte],
                byte_to_character[node.end_byte],
            )
            # Truncation can leave malformed tokens that Tree-sitter recovers as identifiers.
            if identifier and lexical_names_by_span.get(char_span) == identifier:
                identifier_categories[identifier].add(
                    _identifier_category(node, sample.language)
                )
                ast_occurrence_counts[identifier] += 1
        node_stack.extend(reversed(node.children))

    records = []
    for identifier in sorted(identifier_categories):
        occurrences = lexical_offsets.get(identifier, [])
        if not occurrences:
            raise ValueError(
                f"{sample.language}/{sample.sample_id}: AST identifier "
                f"{identifier!r} has no complete lexical occurrence in model input."
            )
        first_start, first_end = occurrences[0]
        first_start_byte = character_to_byte[first_start]
        categories = [
            category
            for category in CATEGORY_PRIORITY
            if category in identifier_categories[identifier]
        ]
        records.append(
            {
                "sample_id": sample.sample_id,
                "language": sample.language,
                "membership": sample.membership,
                "identifier": identifier,
                "primary_category": categories[0],
                "all_categories": categories,
                "first_occurrence_start": first_start,
                "first_occurrence_end": first_end,
                "first_occurrence_source": _source_for_position(
                    first_start_byte, comment_ranges, string_ranges
                ),
                "total_occurrences": len(occurrences),
                "ast_occurrences": ast_occurrence_counts[identifier],
                "identifier_length": len(identifier),
            }
        )
    return records


def validate_identifier_rows(
    sample: Sample, model_input: str, rows: list[dict[str, Any]]
) -> None:
    seen_identifiers = set()
    lexical_offsets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for identifier, start, end in iter_lexical_identifiers(
        model_input, sample.language
    ):
        lexical_offsets[identifier].append((start, end))

    for row in rows:
        identifier = row["identifier"]
        if identifier in seen_identifiers:
            raise AssertionError(
                f"{sample.sample_id}: duplicate identifier row {identifier!r}."
            )
        seen_identifiers.add(identifier)
        start = row["first_occurrence_start"]
        end = row["first_occurrence_end"]
        if not (0 <= start <= end <= len(model_input)):
            raise AssertionError(
                f"{sample.sample_id}/{identifier}: occurrence offsets are out of range."
            )
        if model_input[start:end] != identifier:
            raise AssertionError(
                f"{sample.sample_id}/{identifier}: saved offsets do not select "
                "the identifier in model input."
            )
        occurrences = lexical_offsets.get(identifier, [])
        if not occurrences or (start, end) != occurrences[0]:
            raise AssertionError(
                f"{sample.sample_id}/{identifier}: saved occurrence is not the "
                "earliest complete lexical match."
            )
        if row["total_occurrences"] != len(occurrences):
            raise AssertionError(
                f"{sample.sample_id}/{identifier}: lexical occurrence count mismatch."
            )


def _analyze_model_input(
    sample: Sample,
    model_input: str,
    parser: Any,
    verified_input: VerifiedModelInput | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    identifiers = analyze_model_input(sample, model_input, parser)
    validate_identifier_rows(sample, model_input, identifiers)
    category_counts = {
        category: sum(category in row["all_categories"] for row in identifiers)
        for category in CATEGORY_PRIORITY
    }
    lengths = [row["identifier_length"] for row in identifiers]
    summary = {
        "sample_id": sample.sample_id,
        "language": sample.language,
        "membership": sample.membership,
        "total_unique_identifiers": len(identifiers),
        "unique_function_names": category_counts["function_name"],
        "unique_variable_names": category_counts["variable_name"],
        "unique_parameters": category_counts["parameter"],
        "unique_other_identifiers": category_counts["other_identifier"],
        "first_occurrences_in_code": sum(
            row["first_occurrence_source"] == "code" for row in identifiers
        ),
        "first_occurrences_in_comments": sum(
            row["first_occurrence_source"] == "comment" for row in identifiers
        ),
        "first_occurrences_in_strings": sum(
            row["first_occurrence_source"] == "string" for row in identifiers
        ),
        "mean_identifier_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "median_identifier_length": (
            float(pd.Series(lengths).median()) if lengths else 0.0
        ),
        "total_lexical_identifier_occurrences": sum(
            row["total_occurrences"] for row in identifiers
        ),
        "model_input_character_length": len(model_input),
        "input_alignment_status": (
            "matched" if verified_input is not None else "not_checked"
        ),
        "token_count": (
            verified_input.token_count if verified_input is not None else None
        ),
        "token_sequence_sha256": (
            verified_input.token_sha256 if verified_input is not None else None
        ),
        "decoded_text_matches_model_input": (
            verified_input.decoded_text_matches
            if verified_input is not None
            else None
        ),
    }
    return identifiers, summary


def analyze_verified_sample(
    sample: Sample, verified_input: VerifiedModelInput, parser: Any
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return _analyze_model_input(sample, verified_input.text, parser, verified_input)


def analyze_sample(
    sample: Sample, tokenizer: Tokenizer, parser: Any, max_length: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model_input = prepare_model_input(sample.content, tokenizer, max_length)
    return _analyze_model_input(sample, model_input, parser)


def load_samples_for_language(
    language: str, split: str, sample_limit: int | None = None
) -> list[Sample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The datasets package is required; install the repository requirements."
        ) from exc

    dataset = load_dataset(DATASET_ID, language, split=split)
    required = {"sample_id", "content"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(
            f"{language}/{split} is missing columns: {sorted(missing)}"
        )
    if sample_limit is not None:
        dataset = dataset.select(range(min(sample_limit, len(dataset))))
    has_membership = "membership" in dataset.column_names
    samples = []
    for row_index, row in enumerate(dataset):
        sample_id = row.get("sample_id", row_index)
        content = row["content"]
        if not isinstance(content, str):
            raise TypeError(
                f"{language}/{sample_id}: expected source text, "
                f"got {type(content).__name__}."
            )
        raw_membership = row.get("membership") if has_membership else None
        membership = (
            None
            if raw_membership is None or pd.isna(raw_membership)
            else str(raw_membership)
        )
        if membership not in {None, "member", "non-member"}:
            raise ValueError(
                f"{language}/{sample_id}: unexpected membership "
                f"value {membership!r}."
            )
        samples.append(Sample(sample_id, language, membership, content, split))
    return samples


def load_samples(
    split: str, sample_limit: int | None
) -> list[Sample]:
    splits = ("train", "validation") if split == "both" else (split,)
    samples = []
    with tqdm(
        total=len(LANGUAGES) * len(splits),
        desc="Loading dataset configs",
        unit="config",
    ) as progress:
        for language in LANGUAGES:
            for current_split in splits:
                progress.set_postfix_str(f"{language}/{current_split}")
                samples.extend(
                    load_samples_for_language(
                        language, current_split, sample_limit
                    )
                )
                progress.update(1)

    seen_sample_ids: set[str] = set()
    for sample in samples:
        sample_key = str(sample.sample_id)
        if sample_key in seen_sample_ids:
            raise ValueError(
                f"Duplicate sample_id across selected data: {sample.sample_id!r}. "
                "The output schema has no split column, so samples must be unique."
            )
        seen_sample_ids.add(sample_key)
    return samples


def load_extraction_config(
    artifact_root: Path, language: str
) -> tuple[dict[str, Any] | None, str | None]:
    config_path = artifact_root / language / "extraction_config.json"
    if not config_path.is_file():
        return None, "missing_extraction_config"
    return json.loads(config_path.read_text(encoding="utf-8")), None


def extraction_config_issues(
    config: dict[str, Any],
    language: str,
    split: str,
    max_length: int,
) -> list[str]:
    issues = []
    data_source = config.get("data_source")
    if not isinstance(data_source, dict):
        issues.append("invalid_data_source")
        data_source = {}
    if data_source.get("dataset_id") != DATASET_ID:
        issues.append("dataset_id_mismatch")
    if data_source.get("language") != language:
        issues.append("language_mismatch")
    if split not in data_source.get("splits", []):
        issues.append("split_not_in_extraction")
    if config.get("model_path") != MODEL_ID:
        issues.append("model_path_mismatch")
    if not config.get("tokenizer_path"):
        issues.append("missing_tokenizer_path")
    if config.get("max_length") != max_length:
        issues.append("max_length_mismatch")
    if config.get("truncation_side") != "right":
        issues.append("truncation_side_mismatch")
    if config.get("add_special_tokens") is not False:
        issues.append("special_tokens_setting_mismatch")
    return issues


def load_saved_token_records(
    artifact_root: Path, language: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], set[tuple[str, str]], str | None]:
    language_dir = artifact_root / language
    final_shards = sorted(language_dir.glob("shard-*.parquet"))
    completed_shards = {path.stem for path in final_shards}
    partial_shards = [
        path
        for path in sorted(language_dir.glob("shard-*/part-*.parquet"))
        if path.parent.name not in completed_shards
    ]
    shard_paths = final_shards + partial_shards
    if not shard_paths:
        return {}, set(), "missing_token_shards"

    try:
        import pyarrow.dataset as arrow_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Reading saved token shards requires pyarrow."
        ) from exc

    dataset = arrow_dataset.dataset([str(path) for path in shard_paths], format="parquet")
    required_columns = {
        "sample_id",
        "split",
        "token_ids",
        "token_offsets",
        "token_sha256",
        "n_tokens",
    }
    missing_columns = required_columns.difference(dataset.schema.names)
    if missing_columns:
        return {}, set(), "missing_token_columns:" + ",".join(sorted(missing_columns))

    table = dataset.to_table(columns=sorted(required_columns))
    records: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_keys: set[tuple[str, str]] = set()
    for record in table.to_pylist():
        key = (str(record["sample_id"]), str(record["split"]))
        if key in records:
            duplicate_keys.add(key)
        else:
            records[key] = record
    return records, duplicate_keys, None


def saved_token_shard_paths(artifact_root: Path, language: str) -> list[Path]:
    language_dir = artifact_root / language
    final_shards = sorted(language_dir.glob("shard-*.parquet"))
    completed_shards = {path.stem for path in final_shards}
    partial_shards = [
        path
        for path in sorted(language_dir.glob("shard-*/part-*.parquet"))
        if path.parent.name not in completed_shards
    ]
    return final_shards + partial_shards


def iter_saved_token_record_batches(
    artifact_root: Path,
    language: str,
    columns: list[str],
    batch_size: int = 128,
) -> Iterator[list[dict[str, Any]]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    shard_paths = saved_token_shard_paths(artifact_root, language)
    if not shard_paths:
        raise FileNotFoundError(
            f"No saved token shards found for {language} under {artifact_root}."
        )
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Reading saved token shards requires pyarrow.") from exc

    for shard_path in shard_paths:
        shard = parquet.ParquetFile(shard_path)
        missing_columns = set(columns).difference(shard.schema_arrow.names)
        if missing_columns:
            raise ValueError(
                f"{shard_path} is missing token columns: "
                f"{sorted(missing_columns)}"
            )
        for batch in shard.iter_batches(columns=columns, batch_size=batch_size):
            yield batch.to_pylist()


def _aggregate_summaries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count_columns = (
        "total_unique_identifiers",
        "unique_function_names",
        "unique_variable_names",
        "unique_parameters",
        "unique_other_identifiers",
        "first_occurrences_in_code",
        "first_occurrences_in_comments",
        "first_occurrences_in_strings",
        "total_lexical_identifier_occurrences",
    )

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        unique_identifiers = sum(
            row["total_unique_identifiers"] for row in group
        )
        total_length = sum(
            row["mean_identifier_length"] * row["total_unique_identifiers"]
            for row in group
        )
        result: dict[str, Any] = {
            "samples": len(group),
            **{
                column: sum(row[column] for row in group)
                for column in count_columns
            },
            "mean_identifier_length": (
                total_length / unique_identifiers if unique_identifiers else 0.0
            ),
            "mean_model_input_character_length": (
                sum(row["model_input_character_length"] for row in group)
                / len(group)
                if group
                else 0.0
            ),
        }
        return result

    by_language = {
        language: summarize([row for row in rows if row["language"] == language])
        for language in LANGUAGES
    }
    membership_values = ("member", "non-member", None)
    by_membership = {
        "unknown" if membership is None else membership: summarize(
            [row for row in rows if row["membership"] == membership]
        )
        for membership in membership_values
        if any(row["membership"] == membership for row in rows)
    }
    by_language_and_membership = [
        {
            "language": language,
            "membership": membership,
            **summarize(
                [
                    row
                    for row in rows
                    if row["language"] == language
                    and row["membership"] == membership
                ]
            ),
        }
        for language in LANGUAGES
        for membership in membership_values
        if any(
            row["language"] == language and row["membership"] == membership
            for row in rows
        )
    ]
    return {
        "overall": summarize(rows),
        "by_language": by_language,
        "by_membership": by_membership,
        "by_language_and_membership": by_language_and_membership,
    }


def _publish_outputs(
    output_dir: Path,
    identifier_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    analysis_summary: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = [output_dir / name for name in OUTPUT_FILENAMES]
    existing = [path for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing analysis output(s): "
            + ", ".join(str(path) for path in existing)
        )

    identifiers = pd.DataFrame(
        identifier_rows,
        columns=(
            "sample_id",
            "language",
            "membership",
            "identifier",
            "primary_category",
            "all_categories",
            "first_occurrence_start",
            "first_occurrence_end",
            "first_occurrence_source",
            "total_occurrences",
            "ast_occurrences",
            "identifier_length",
        ),
    )
    samples = pd.DataFrame(
        sample_rows,
        columns=(
            "sample_id",
            "language",
            "membership",
            "total_unique_identifiers",
            "unique_function_names",
            "unique_variable_names",
            "unique_parameters",
            "unique_other_identifiers",
            "first_occurrences_in_code",
            "first_occurrences_in_comments",
            "first_occurrences_in_strings",
            "mean_identifier_length",
            "median_identifier_length",
            "total_lexical_identifier_occurrences",
            "model_input_character_length",
            "input_alignment_status",
            "token_count",
            "token_sequence_sha256",
            "decoded_text_matches_model_input",
        ),
    )

    with tempfile.TemporaryDirectory(
        prefix=".first-occurrence-", dir=output_dir
    ) as temporary_directory:
        temporary_dir = Path(temporary_directory)
        temporary_paths = [
            temporary_dir / OUTPUT_FILENAMES[0],
            temporary_dir / OUTPUT_FILENAMES[1],
            temporary_dir / OUTPUT_FILENAMES[2],
        ]
        try:
            identifiers.to_parquet(temporary_paths[0], index=False)
            samples.to_parquet(temporary_paths[1], index=False)
        except ImportError as exc:
            raise RuntimeError(
                "Writing Parquet requires pyarrow or fastparquet."
            ) from exc
        temporary_paths[2].write_text(
            json.dumps(analysis_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        published = []
        try:
            for temporary_path, destination in zip(temporary_paths, destinations):
                os.link(temporary_path, destination)
                published.append(destination)
        except Exception:
            for destination in published:
                destination.unlink(missing_ok=True)
            raise


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")
    existing = [
        output_dir / name for name in OUTPUT_FILENAMES if (output_dir / name).exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing analysis output(s): "
            + ", ".join(str(path) for path in existing)
        )

    try:
        import tokenizers
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The transformers and tokenizers packages are required to verify saved "
            "StarCoder2 token IDs."
        ) from exc

    parsers = load_parsers()
    dataset_samples = load_samples(args.split, args.sample_limit)
    identifier_rows = []
    sample_rows = []
    alignment_counts: Counter[str] = Counter()
    alignment_counts_by_language: dict[str, Counter[str]] = defaultdict(Counter)
    reason_counts: dict[str, Counter[str]] = {
        "mismatched": Counter(),
        "unverifiable": Counter(),
    }
    alignment_examples: dict[str, list[dict[str, str]]] = {
        "mismatched": [],
        "unverifiable": [],
    }
    tokenizer_metadata_by_language: dict[str, dict[str, Any]] = {}
    tokenizer_cache: dict[str, Any] = {}
    decoded_text_matches = 0
    decoded_text_differs = 0

    for language in LANGUAGES:
        language_samples = [
            sample for sample in dataset_samples if sample.language == language
        ]
        if not language_samples:
            continue

        config, config_error = load_extraction_config(args.token_artifacts_dir, language)
        records, duplicate_keys, artifact_error = load_saved_token_records(
            args.token_artifacts_dir, language
        )
        config_issues_by_split = {
            sample.split: (
                extraction_config_issues(
                    config, language, sample.split, args.max_length
                )
                if config is not None
                else []
            )
            for sample in language_samples
        }

        tokenizer = None
        tokenizer_error = None
        if config is not None and config.get("tokenizer_path"):
            tokenizer_path = str(config["tokenizer_path"])
            if tokenizer_path not in tokenizer_cache:
                tokenizer_cache[tokenizer_path] = AutoTokenizer.from_pretrained(
                    tokenizer_path,
                    use_fast=True,
                )
            tokenizer = tokenizer_cache[tokenizer_path]
            if not getattr(tokenizer, "is_fast", False):
                tokenizer_error = "current_tokenizer_is_not_fast"
            else:
                tokenizer.truncation_side = "right"

        tokenizer_metadata: dict[str, Any] = {
            "extraction_config": config,
            "extraction_config_error": config_error,
            "extraction_config_issues_by_split": config_issues_by_split,
            "artifact_error": artifact_error,
        }
        if tokenizer is not None:
            tokenizer_metadata.update(
                {
                    "name_or_path": tokenizer.name_or_path,
                    "class": type(tokenizer).__name__,
                    "is_fast": bool(tokenizer.is_fast),
                    "truncation_side": tokenizer.truncation_side,
                    "padding_side": tokenizer.padding_side,
                    "model_max_length": int(tokenizer.model_max_length),
                    "current_revision": getattr(tokenizer, "init_kwargs", {}).get(
                        "_commit_hash"
                    ),
                    "special_tokens_map": {
                        key: str(value)
                        for key, value in tokenizer.special_tokens_map.items()
                    },
                    "transformers_version": transformers.__version__,
                    "tokenizers_version": tokenizers.__version__,
                    "use_fast": True,
                    "add_special_tokens": False,
                    "max_length_tokens": args.max_length,
                    "truncation_side_requested": "right",
                }
            )
        tokenizer_metadata_by_language[language] = tokenizer_metadata

        with tqdm(
            language_samples,
            desc=f"Verifying and analyzing {language}/{args.split}",
            unit="sample",
        ) as progress:
            for sample in progress:
                sample_key = (str(sample.sample_id), sample.split)
                verification: InputVerification
                issues = config_issues_by_split[sample.split]
                if config is None:
                    verification = InputVerification(
                        "unverifiable", config_error or "missing_extraction_config", None
                    )
                elif issues:
                    verification = InputVerification(
                        "mismatched",
                        "extraction_config_mismatch:" + ",".join(issues),
                        None,
                    )
                elif artifact_error is not None:
                    verification = InputVerification(
                        "unverifiable", artifact_error, None
                    )
                elif tokenizer_error is not None:
                    verification = InputVerification(
                        "unverifiable", tokenizer_error, None
                    )
                elif sample_key in duplicate_keys:
                    verification = InputVerification(
                        "mismatched", "duplicate_saved_token_records", None
                    )
                elif sample_key not in records:
                    verification = InputVerification(
                        "unverifiable", "missing_saved_token_record", None
                    )
                else:
                    verification = verify_saved_token_record(
                        sample,
                        records[sample_key],
                        tokenizer,
                        args.max_length,
                    )

                alignment_counts[verification.status] += 1
                alignment_counts_by_language[language][verification.status] += 1
                if verification.status != "matched":
                    reason = verification.reason or "unspecified"
                    reason_counts[verification.status][reason] += 1
                    examples = alignment_examples[verification.status]
                    if len(examples) < 20:
                        examples.append(
                            {
                                "sample_id": str(sample.sample_id),
                                "language": language,
                                "split": sample.split,
                                "reason": reason,
                            }
                        )
                else:
                    if verification.model_input is None:
                        raise AssertionError(
                            "Matched token verification did not provide model input."
                        )
                    current_identifiers, sample_summary = analyze_verified_sample(
                        sample, verification.model_input, parsers[language]
                    )
                    identifier_rows.extend(current_identifiers)
                    sample_rows.append(sample_summary)
                    if verification.model_input.decoded_text_matches:
                        decoded_text_matches += 1
                    else:
                        decoded_text_differs += 1

                progress.set_postfix(
                    matched=alignment_counts["matched"],
                    mismatched=alignment_counts["mismatched"],
                    unverifiable=alignment_counts["unverifiable"],
                )

    keys = [
        (str(row["sample_id"]), row["identifier"])
        for row in identifier_rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate (sample_id, identifier) rows were produced.")

    fully_aligned = (
        alignment_counts["matched"] == len(dataset_samples)
        and alignment_counts["mismatched"] == 0
        and alignment_counts["unverifiable"] == 0
    )
    summary = {
        "dataset_id": DATASET_ID,
        "model_id": MODEL_ID,
        "split": args.split,
        "max_length_tokens": args.max_length,
        "truncation": "right tokenizer truncation; add_special_tokens=False",
        "token_artifacts_dir": str(args.token_artifacts_dir),
        "tokenizer_configuration_by_language": tokenizer_metadata_by_language,
        "input_alignment": {
            "requested_samples": len(dataset_samples),
            "matched_samples": alignment_counts["matched"],
            "mismatched_samples": alignment_counts["mismatched"],
            "unverifiable_samples": alignment_counts["unverifiable"],
            "fully_aligned": fully_aligned,
            "decoded_text_matches_model_input": decoded_text_matches,
            "decoded_text_differs_from_model_input": decoded_text_differs,
            "by_language": {
                language: {
                    status: alignment_counts_by_language[language][status]
                    for status in ("matched", "mismatched", "unverifiable")
                }
                for language in LANGUAGES
                if language in alignment_counts_by_language
            },
            "reason_counts": {
                status: dict(reason_counts[status])
                for status in ("mismatched", "unverifiable")
            },
            "examples": alignment_examples,
            "token_hash": (
                "SHA-256 of compact JSON serialization of the saved token ID list"
            ),
            "decode_policy": (
                "Decoded text is compared with the source span for diagnostics; "
                "character offsets use original content and saved tokenizer offsets."
            ),
        },
        "category_primary_priority": list(CATEGORY_PRIORITY),
        **_aggregate_summaries(sample_rows),
    }
    _publish_outputs(output_dir, identifier_rows, sample_rows, summary)
    print(
        "Token alignment: "
        f"matched={alignment_counts['matched']}, "
        f"mismatched={alignment_counts['mismatched']}, "
        f"unverifiable={alignment_counts['unverifiable']}, "
        f"fully_aligned={fully_aligned}"
    )
    print(
        "Decoded text comparisons: "
        f"exact={decoded_text_matches}, differs from source span={decoded_text_differs}"
    )
    print(f"Saved identifier rows: {output_dir / OUTPUT_FILENAMES[0]}")
    print(f"Saved sample summaries: {output_dir / OUTPUT_FILENAMES[1]}")
    print(f"Saved aggregate summary: {output_dir / OUTPUT_FILENAMES[2]}")


if __name__ == "__main__":
    main()
