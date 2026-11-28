"""AAMI N/S/V/F/Q mapping of MIT-BIH beat annotation symbols (configs/labels.json)."""
from collections import Counter

from .common import load_config


class LabelMap:
    def __init__(self, cfg=None):
        cfg = cfg or load_config('labels')
        self.classes = list(cfg['classes'])
        self.groups = cfg['groups']
        self.excluded = cfg['excluded_symbols']
        self.symbol_to_index = {}
        for group, symbols in self.groups.items():
            for symbol in symbols:
                if symbol in self.symbol_to_index:
                    raise ValueError(f'Symbol {symbol!r} mapped twice')
                if symbol in self.excluded:
                    raise ValueError(f'Symbol {symbol!r} is both mapped and excluded')
                self.symbol_to_index[symbol] = self.classes.index(group)

    def is_beat(self, symbol):
        return symbol in self.symbol_to_index

    def index(self, symbol):
        return self.symbol_to_index[symbol]

    def exclusion_reason(self, symbol):
        if symbol in self.symbol_to_index:
            return None
        if symbol in self.excluded:
            return 'excluded_symbol'
        return 'unmapped_symbol'

    def summarize(self, symbols):
        """Counts of mapped classes and of excluded/unmapped symbols."""
        mapped, excluded, unmapped = Counter(), Counter(), Counter()
        for symbol in symbols:
            reason = self.exclusion_reason(symbol)
            if reason is None:
                mapped[self.classes[self.index(symbol)]] += 1
            elif reason == 'excluded_symbol':
                excluded[symbol] += 1
            else:
                unmapped[symbol] += 1
        return {'classes': {c: mapped.get(c, 0) for c in self.classes},
                'excluded_symbols': dict(excluded), 'unmapped_symbols': dict(unmapped)}
