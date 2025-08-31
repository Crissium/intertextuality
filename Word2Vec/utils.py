import os
from typing import Generator


class OTACorpus:
	def __init__(self, root: str, sentence_sep: str = '\u00a6') -> None:
		self._root = root
		self._sentence_sep = sentence_sep
	
	def __iter__(self) -> Generator[list[str], None, None]:
		for filename in os.listdir(self._root):
			with open(os.path.join(self._root, filename)) as f:
				for sentence in f.read().split(self._sentence_sep):
					if sentence:
						yield sentence.split()