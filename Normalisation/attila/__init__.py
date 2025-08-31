import re
import unicodedata

from multidict import MultiDict

from sibel import Speller

sentence_seps = ('.', '?', '!', ';', '…')
normalised_sentence_sep = '\u00a6'

SUGGESTION_BANNED_CHARS = ("'", '"', '‘', '’', '“', '”')
speller = Speller('Hunspell', 'en_archaic')
speller_modern = Speller('Hunspell', 'en_GB')

archaic_forms = {
	# Second person singular
	'shalt': 'shall',
	'shouldst': 'should',
	'dost': 'do',
	'didst': 'do', # Shouldn't be 'did', since we are looking for the lemma
	'canst': 'can',
	'couldst': 'could',
	'hast': 'have',
	'hadst': 'had',
	'mayst': 'may',
	'mightest': 'might',
	'wilt': 'will',
	'wouldst': 'would',
	'art': 'be',
	'wert': 'be',
	'wast': 'be',

	# Third person singular
	'doth': 'do',
	'hath': 'have',

	# Potential errors
	'blest': 'bless',
	'knowest': 'know',
	'knoweth': 'know'
}
common_contractions = {
	"'t": 'it',
	"'tis": 'it is',
	"'twas": 'it was',
	"'twill": 'it will',
	"'twould": 'it would',
	"'twere": 'it were',
	"o'er": 'over',
	"ne'er": 'never',
	"e'er": 'ever',
	"e'en": 'even',
	"th'": 'the',
	"t'": 'to',
	"t'other": 'the other',
	"t'another": 'the other',
	"thro'": 'through',
	"i'": 'in',
	"'mongst": 'amongst',
	"'gainst": 'against',
	"'neath": 'beneath',
	"'fore": 'before',
	"'tween": 'between',
	"'twixt": 'betwixt',
	"'midst": 'amidst',
	"'tisn't": 'it is not',
	"'twasn't": 'it was not',
	"'em": 'them',
	"do'st": 'do'
}
obsolete_spellings = {
	'vs': 'us',
	'vp': 'up',
	'vppe': 'up',
	'vpon': 'upon',
	'vnto': 'unto',
	'vntill': 'until',
	'al': 'all',
	'alwaies': 'always',
	'wᵗ': 'with',
	'wt': 'with',
	'yᵗ': 'that',
	'yt': 'that',
	'beeing': 'being', # bee -> be is not safe
}

re_space_before_sentence_sep = re.compile(f' ([{"".join(sentence_seps)}])')
# # <P 234>, <R 5>, etc.
# re_editorial_marks = re.compile(r'<[A-Z]+ \d+>')
# Well we'd better remove everything between angle brackets
re_editorial_marks = re.compile(r'<[^>]+?>')
re_footnote_markers = re.compile(r'\[\d+\]')

token_max_length = len('antidisestablishmentarianism')


def remove_diacritics(s: str) -> str:
	return ''.join(
		c for c in unicodedata.normalize('NFKD', s)
		if unicodedata.category(c) != 'Mn' and not unicodedata.combining(c)
	)


def remove_hyphenation(s: str) -> str:
	return s.replace('-\n', '').replace('‐\n', '')


def ispunct(word: str) -> bool:
	for c in word:
		category = unicodedata.category(c)
		if category[0] != 'P' and category[0] != 'S':
			return False
	return True


def strip_punct_and_digits(word: str) -> str:
	start = 0
	while start < len(word) and (ispunct(word[start]) or word[start].isdigit()):
		start += 1
	end = len(word)
	while end > start and (ispunct(word[end - 1]) or word[end - 1].isdigit()):
		end -= 1
	return word[start:end]


def transform_punct(s: str) -> str:
	return s.replace('‘', "'").replace('’', "'").replace('“', '"').replace('”', '"')\
			.replace('-', ' ').replace('...', '…')


def is_whitespace(c: str) -> bool:
	category = unicodedata.category(c)
	return category[0] == 'Z' or category == 'Cc'


def compress_whitespace(s: str) -> str:
	buf = []
	i = 0
	while i < len(s) and is_whitespace(s[i]):
		i += 1
	while i < len(s):
		if is_whitespace(s[i]):
			buf.append(' ')
			while i < len(s) and is_whitespace(s[i]):
				i += 1
		else:
			buf.append(s[i])
			i += 1
	if len(buf) > 0 and buf[-1] == ' ':
		buf.pop()

	s = ''.join(buf)

	return re_space_before_sentence_sep.sub(r'\1', s)


def dehyphenate(s: str) -> str:
	return s.replace(' - ', '\u2014').replace('- ', '').replace(' -', '')


def expand_apostrophe(word: str) -> str:
	num_quotes = word.count("'")
	if num_quotes < 1:
		return word
	elif num_quotes > 1:
		word = word.strip("'")
		if word.count("'") < 1:
			return word
	
	# Common contractions
	if word.casefold() in common_contractions:
		return common_contractions[word.casefold()]

	if speller.spell(word):
		return word
	
	components = word.split("'")
	front = components[0]
	back = components[-1]
	if len(front) == 0 or len(back) == 0: # Could be indirect speech
		return word
	
	# Constructs like th'executor
	if (front == 'th' or front == 'Th') and speller.spell(back):
		return f'{front}e {back}'
	
	# Constructs like t'anticipate
	if (front == 't' or front == 'T') and speller.spell(back):
		return f'{front}o {back}'

	expanded = word
	len_shortest = 1000
	for suggestion in filter(
		lambda suggestion: all(c not in suggestion for c in SUGGESTION_BANNED_CHARS) \
			and all(component in suggestion for component in components[1:-1])
			and suggestion.startswith(front) and suggestion.endswith(back),
		speller.suggest(word)
	):
		if len(suggestion) >= len(word) and len(suggestion) < len_shortest:
			expanded = suggestion
			len_shortest = len(suggestion)

	return expanded


u_v_rule = MultiDict({
	'u': 'v',
	'v': 'u',
	'U': 'V',
	'V': 'U'
})

i_j_rule = MultiDict({
	'i': 'j',
	'j': 'i',
	'I': 'J',
	'J': 'I'
})

y_i_rule = MultiDict({
	'y': 'i',
	'i': 'y',
	'Y': 'I',
	'I': 'Y'
})

ck_rule = MultiDict([
	('ck', 'c'),
	('ck', 'k'),
])

ph_f_rule = MultiDict({
	'ph': 'f',
	'Ph': 'F'
})

ee_ea_rule = MultiDict({
	'ee': 'ea',
	'Ee': 'Ea'
})

ll_l_rule = MultiDict({
	'll': 'l',
	'Ll': 'L'
})

ae_e_rule = MultiDict({
	'ae': 'e',
	'Ae': 'E',
	'e': 'ae',
	'E': 'Ae'
})

oe_e_rule = MultiDict({
	'oe': 'e',
	'Oe': 'E',
	'e': 'oe',
	'E': 'Oe'
})

all_rules = MultiDict()
# all_rules.extend(u_v_rule)
# all_rules.extend(i_j_rule)
# all_rules.extend(y_i_rule)
# all_rules.extend(ck_rule)
# all_rules.extend(ph_f_rule)
# all_rules.extend(ee_ea_rule)
# all_rules.extend(ll_l_rule)
all_rules.extend(ae_e_rule)
all_rules.extend(oe_e_rule)


# def generate_candidates(word: str, rule: MultiDict[str, str], index: int = 0, current_word: str = '') -> list[str]:
# 	if index == len(word):
# 		return [current_word]
	
# 	candidates = []
# 	c = word[index]
# 	if c in rule:
# 		for replacement in rule.getall(c):
# 			candidates.extend(generate_candidates(word, rule, index + 1, current_word + replacement))
	
# 	if index < len(word) - 1:
# 		cc = word[index:index + 2]
# 		if cc in rule:
# 			for replacement in rule.getall(cc):
# 				candidates.extend(generate_candidates(word, rule, index + 2, current_word + replacement))
	
# 	candidates.extend(generate_candidates(word, rule, index + 1, current_word + c))
	
# 	return candidates


def generate_candidates(word: str, rule: MultiDict[str, str]) -> list[str]:
	stack = [(0, '')]
	candidates = []

	while stack:
		index, current_word = stack.pop()
		if index == len(word):
			candidates.append(current_word)
			continue

		c = word[index]
		if c in rule:
			for replacement in rule.getall(c):
				stack.append((index + 1, current_word + replacement))

		if index < len(word) - 1:
			cc = word[index:index + 2]
			if cc in rule:
				for replacement in rule.getall(cc):
					stack.append((index + 2, current_word + replacement))

		stack.append((index + 1, current_word + c))

	return candidates


def normalise_spelling(word: str) -> str:
	"""
	Early Modern English:
	1. long s -> s, ae/oe ligatures -> ae/oe
	2. u <-> v
	3. i <-> j
	4. y <-> i
	5. vv -> w
	6. ck -> c/k
	7. ph -> f
	8. t$ -> ed
	9. (')d$ -> ed
	10. e$ -> REMOVE
	11. es$ -> s
	12. ie$ -> y
	13. ee -> ea
	14. ement$ -> ment
	15. ence$ -> ance
	16. ll -> l
	17. ae -> e
	18. oe -> e

	Americanisms:
	1. or$ -> our
	2. re$ -> er
	3. se$ -> ce
	4. yze$ -> yse and conjugated forms
	5. led$ -> lled, ling$ -> lling, ler$ -> ller, lor$ -> llor
	6. e -> ae/oe
	7. og$ -> ogue
	"""
	if (expanded := expand_apostrophe(word)) != word:
		return expanded

	if speller_modern.spell(word):
		return word
	
	if word in obsolete_spellings:
		return obsolete_spellings[word]
	
	word = word.replace('ſ', 's')
	word = word.replace('vv', 'w').replace('VV', 'W').replace('Vv', 'W')
	word = word.replace('æ', 'ae').replace('Æ', 'Ae')
	word = word.replace('œ', 'oe').replace('Œ', 'Oe')

	if speller_modern.spell(word):
		return word
	
	candidates = generate_candidates(word, all_rules)
	for candidate in candidates:
		if speller_modern.spell(candidate):
			return candidate
	
	for candidate in candidates:
		if "'" in candidate and (expanded := expand_apostrophe(candidate)) != candidate:
			return expanded
		
		for suffix, replacement in [
			# ('t', 'ed'),
			# ("'d", 'ed'),
			# ('d', 'ed'),
			# ('e', ''),
			# ('es', 's'),
			# ('ie', 'y'),
			('ement', 'ment'),
			('ence', 'ance'),
			('or', 'our'),
			('re', 'er'),
			('se', 'ce'),
			('yze', 'yse'),
			('yzes', 'yses'),
			('yzed', 'ysed'),
			('yzing', 'ysing'),
			('led', 'lled'),
			('ling', 'lling'),
			('ler', 'ller'),
			('lor', 'llor'),
			('og', 'ogue')
		]:
			if candidate.endswith(suffix):
				candidate = candidate[:-len(suffix)] + replacement
				if speller_modern.spell(candidate):
					return candidate
				elif "'" in candidate and (expanded := expand_apostrophe(candidate)) != candidate:
					return expanded
				
	return word


def lemmatise_est_eth(word: str) -> str:
	"""
	Handles archaic regular second/third person singular verb forms.
	Examples:
	shouldst, canst, dost, hast
	sayest
	criest, liest
	runneth
	"""
	# Shortcut for common words already recognised by the modern speller
	if word in archaic_forms:
		return archaic_forms[word]

	if speller_modern.spell(word):
		return word
	
	st_stripped = word[:-2]
	if speller_modern.spell(st_stripped):
		return st_stripped
	
	est_stripped = word[:-3]
	if speller_modern.spell(est_stripped):
		return est_stripped
	
	if est_stripped[-1] == 'i':
		y_restored = est_stripped[:-1] + 'y'
		if speller_modern.spell(y_restored):
			return y_restored
	
	if speller_modern.spell(est_stripped[:-1]):
		return est_stripped[:-1]
	
	return word
