"""Immutable ordinary-BPE backend for the reviewed Qwen tokenizer only."""
import hashlib
import json
from pathlib import Path

TOKENIZER_SHA256 = '0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3'
CONFIG_SHA256 = 'b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27'


class LiteralBackend:
    def __init__(self, directory, original):
        from tokenizers import Tokenizer
        path = Path(directory)
        raw = (path / 'tokenizer.json').read_bytes()
        config = (path / 'tokenizer_config.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256 or hashlib.sha256(config).hexdigest() != CONFIG_SHA256:
            raise ValueError('Literal encoding requires the reviewed pinned Qwen tokenizer.')
        document = json.loads(raw)
        self.added = {item['content']: item['id'] for item in document['added_tokens']}
        if original.get_added_vocab() != self.added:
            raise ValueError('The runtime added vocabulary differs from the pinned tokenizer.')
        forbidden = set(self.added.values()) | set(original.all_special_ids)
        model = document['model']; vocab = model['vocab']
        if model['type'] != 'BPE' or len(set(vocab.values())) != len(vocab) or forbidden.intersection(vocab.values()):
            raise ValueError('Literal BPE vocabulary aliases reserved IDs.')
        for merge in model['merges']:
            left, right = merge.split(' ') if isinstance(merge, str) else merge
            if left not in vocab or right not in vocab or left + right not in vocab:
                raise ValueError('Literal BPE merges leave the reviewed vocabulary.')
        baseline = json.loads(Tokenizer.from_str(raw.decode()).to_str())
        variant = dict(document, added_tokens=[], normalizer=None, post_processor=None)
        if variant.get('truncation') is not None or variant.get('padding') is not None:
            raise ValueError('Literal backend cannot have implicit truncation or padding.')
        self.ordinary = Tokenizer.from_str(json.dumps(variant, ensure_ascii=False))
        canonical = json.loads(self.ordinary.to_str())
        if any(canonical[key] != baseline[key] for key in ('model', 'pre_tokenizer', 'decoder')):
            raise ValueError('Literal backend changed a retained tokenizer component.')
        self.original = original
        self.markers = tuple(self.added)

    def encode(self, segments, *, max_tokens=None):
        # Coalesce adjacent literal spans so ordinary BPE merges across ordinary
        # scaffold/data boundaries remain identical where no collision exists.
        segments = tuple(segments)
        ids = []; pending = []
        def flush():
            if pending:
                ids.extend(self.ordinary.encode(''.join(pending), add_special_tokens=False).ids)
                pending.clear()
        for segment in segments:
            if segment.control:
                flush()
                if segment.text not in self.added:
                    raise ValueError('Renderer emitted an unknown control.')
                ids.append(self.added[segment.text])
            else:
                pending.append(segment.text)
        flush()
        if max_tokens is not None and len(ids) > max_tokens:
            raise ValueError('Literal prompt exceeds the configured model context.')
        visible = ''.join(segment.text for segment in segments)
        if self.original.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != visible:
            raise ValueError('Literal prompt does not roundtrip byte-for-byte.')
        return ids
