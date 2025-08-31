import csv
import os
import regex as re
import yaml

import nltk
import nltk.tokenize
from nltk.stem.wordnet import WordNetLemmatizer

import attila
from tei_reader import TeiReader

from concurrent.futures import ProcessPoolExecutor

lemmatiser = WordNetLemmatizer()


def correct_spelling(word: str) -> str:
	if len(word) > 0 and not word[0].isupper() and not attila.speller_modern.spell(word):
		if len(suggestions := attila.speller_modern.suggest(word)) > 0:
			return suggestions[0]

	return word


def lemmatise_tokens(text: str) -> list[str]:
	tokens = []

	# nltk_tokenised = nltk.word_tokenize(text)
	# nltk_tokenised_fixed = []
	# # Workaround for [verb]'d being tokenised as [verb, 'd]
	# for i, token in enumerate(nltk_tokenised):
	# 	if token == "'d" and i > 0:
	# 		nltk_tokenised_fixed[-1] += "'d"
	# 	else:
	# 		nltk_tokenised_fixed.append(token)
	for sentence in nltk.sent_tokenize(text):
		for word, pos in nltk.pos_tag(nltk.word_tokenize(sentence, preserve_line=True)):
			if len(word) > attila.token_max_length:
				continue

			word = word.strip('"')
			word = attila.normalise_spelling(word)

			if len(word) == 0:
				continue

			if word.count(' ') == 1:
				# th'executor, t'anticipate
				pre, word = word.split(' ')
				tokens.append(pre)

			# lower = word.lower()
			word_punct_stripped = attila.strip_punct_and_digits(word)

			# The POS tagger doesn't work for early modern English
			# if lower in attila.archaic_forms or lower.endswith('st') or lower.endswith('th'):
			# 	lemma = attila.lemmatise_est_eth(lower)
			# 	if lemma != lower:
			# 		tokens.append(attila.strip_punct_and_digits(lemma))
			# 		continue
			
			if word in attila.sentence_seps:
				tokens.append(attila.normalised_sentence_sep)
			elif pos[0].lower() in ['a', 'n', 'v']:
				tokens.append(lemmatiser.lemmatize(correct_spelling(word_punct_stripped), pos[0].lower()))
			# Preserve possessive ('s, ') and alphabetical words only
			elif pos == 'POS':
				tokens.append("'s")
			elif word_punct_stripped.isalpha() and not attila.ispunct(word):
				tokens.append(correct_spelling(word_punct_stripped))

	return tokens


re_gutenberg_start = re.compile(r'\*\*\* START OF [^\*]+ \*\*\*')
re_gutenberg_end = re.compile(r'\*\*\* END OF [^\*]+ \*\*\*')


def preprocess_plaintext(text: str) -> list[str]:
	if (start_match := re_gutenberg_start.search(text)) is not None:
		text = text[start_match.end():]
	if (end_match := re_gutenberg_end.search(text)) is not None:
		text = text[:end_match.start()]
	
	text = attila.re_editorial_marks.sub('', text)
	text = attila.re_footnote_markers.sub('', text)
	text = text.replace('_', '')

	text = attila.dehyphenate(
			attila.compress_whitespace(
				attila.transform_punct(
					attila.remove_hyphenation(
						attila.remove_diacritics(text)
					)
				)
			)
		)
	
	print('Text cleaned')
	
	return [
		token.casefold()
		for token in lemmatise_tokens(text)
	]


def preprocess_samuels(tsv_filename: str) -> list[str]:
	tokens = []
	with open(tsv_filename, 'r', newline='', encoding='utf-8') as tsv_file:
		tsv_reader = csv.reader(tsv_file, delimiter='\t', quoting=csv.QUOTE_NONE)
		# We are only interested in the first two columns (original and annotation)
		for row in tsv_reader:
			if len(row) < 2:
				continue

			original = row[0]
			annotation = row[1]
			if annotation == "'s":
				tokens.append("'s")
			elif annotation == 'XMLCODE' or (not annotation.isalpha() and '-' not in annotation):
				continue
			elif annotation == 'PUNC':
				if original in attila.sentence_seps:
					tokens.append(attila.normalised_sentence_sep)
			else:
				annotation = annotation.replace('-', ' ')
				for word in annotation.split():
					capitalised = attila.remove_diacritics(word).capitalize()
					normalised = attila.normalise_spelling(capitalised)
					for token in normalised.split():
						if len(token) > attila.token_max_length:
							continue

						token = token.casefold()
						if token in attila.archaic_forms or token.endswith('st') or token.endswith('th'):
							token = attila.lemmatise_est_eth(token)

						tokens.append(token)

	return tokens


def tokenise(author: str, title: str, source_filename: str, output_dir: str) -> bool:
	print(f'Tokenising {author} - {title}')
	try:
		if source_filename.endswith('.tsv'):
			tokens = preprocess_samuels(source_filename)
		else:
			if source_filename.endswith('.xml'):
				text = TeiReader.read_file(source_filename).text
			else:
				with open(source_filename) as f:
					text = f.read()
			tokens = preprocess_plaintext(text)
		with open(os.path.join(output_dir, f'{author} - {title}.txt'), 'w') as f:
			f.write('\n'.join(tokens))
	except:
		raise
		return False
	else:
		return True
	

if __name__ == '__main__':
	tokenise('Jack London', 'Martin Eden', 'Jack London - Martin Eden.txt', '.')


# if __name__ == '__main__':
# 	original_files_dir = '../Data/Intertextuality Dissertation/Files'
# 	tokenised_files_dir = '../Data/Intertextuality Dissertation/Tokenised'
# 	with open('../Data/Intertextuality Dissertation/list.yaml') as f:
# 		authors = yaml.load(f, yaml.CLoader)
# 	with open('../Data/Intertextuality Dissertation/files.yaml') as f:
# 		file_list = yaml.load(f, yaml.CLoader)

# 	# results = []

# 	# with ProcessPoolExecutor(20) as executor:
# 	# 	for author in authors:
# 	# 		author_name = author['name']
# 	# 		for book in author['books']:
# 	# 			book_title = book['title']
# 	# 			for source_file in file_list:
# 	# 				if source_file['author'] == author_name and source_file['title'] == book_title:
# 	# 					if os.path.isfile(os.path.join(tokenised_files_dir, f'{author_name} - {book_title}.txt')):
# 	# 						break

# 	# 					source_filename = os.path.join(original_files_dir, source_file['filename'])
# 	# 					# executor.submit(tokenise, author_name, book_title, source_filename, tokenised_files_dir)
# 	# 					results.append((
# 	# 						author_name,
# 	# 						book_title,
# 	# 						source_filename,
# 	# 						executor.submit(tokenise, author_name, book_title, source_filename, tokenised_files_dir)
# 	# 					))
# 	# 					break

# 	# for author_name, book_title, source_filename, result in results:
# 	# 	if not result.result():
# 	# 		print(f'Failed to process {author_name} - {book_title} ({source_filename})')

# 	# Run sequentially
# 	for author in authors:
# 		author_name = author['name']
# 		for book in author['books']:
# 			book_title = book['title']
# 			for source_file in file_list:
# 				if source_file['author'] == author_name and source_file['title'] == book_title:
# 					if os.path.isfile(os.path.join(tokenised_files_dir, f'{author_name} - {book_title}.txt')):
# 						break

# 					source_filename = os.path.join(original_files_dir, source_file['filename'])
# 					if not tokenise(author_name, book_title, source_filename, tokenised_files_dir):
# 						print(f'Failed to process {author_name} - {book_title} ({source_filename})')
# 					break

				