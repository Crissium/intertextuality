import cupy as cp
import json
import numpy as np
import os
import sys
import time
import traceback
from gensim.models import Word2Vec


file_storage = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Data', 'Intertextuality Dissertation', 'Tokenised')
sentence_sep = '\u00a6'
model = Word2Vec.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Model', 'Word2Vec.model'))
wv = model.wv
vocab = set(wv.key_to_index.keys())
stopwords = set(list(wv.key_to_index.keys())[:500])
stopwords.add('chapter')
del model

threshold = 0.2
max_number_ngrams_per_batch = 45000


def extract_ngram_vectors(file_path: str, n: int = 3) -> np.ndarray:
	with open(file_path) as f:
		sentences = f.read().split(sentence_sep)
	
	ngrams = []
	for sentence in sentences:
		words = sentence.split()
		for i in range(len(words) - n + 1):
			ngram = words[i:i+n]
			if any(word not in vocab for word in ngram):
				continue

			# If more than half of the words are stopwords, ignore the ngram
			if sum(word in stopwords for word in ngram) > n // 2:
				continue

			ngrams.append(np.mean([wv[word] for word in ngram], axis=0, dtype=np.float32))

	return np.stack(ngrams)


def compute_cosine(m1: cp.ndarray, m2: cp.ndarray) -> float:
	norm1 = cp.linalg.norm(m1, axis=1)
	norm2 = cp.linalg.norm(m2, axis=1)
	norm_product = cp.outer(norm1, norm2)
	del norm1
	del norm2
	product = cp.matmul(m1, m2.T)
	del m1
	del m2
	cosines = product / norm_product
	del product
	del norm_product
	mask = cp.abs(cosines) > threshold
	return cp.mean(cosines[mask]).item()


def update_results(result_filename: str, results: list[dict[str, str | float]]) -> None:
	with open(result_filename, 'w') as f:
		json.dump(results, f, ensure_ascii=False, indent=4)


def main(task_file: str, device_id: int) -> None:
	cp.cuda.Device(device_id).use()

	with open(task_file) as f:
		tasks = json.load(f)

	base_filename = os.path.splitext(task_file)[0]
	result_filename = f'{base_filename}_result.json'
	if os.path.isfile(result_filename):
		with open(result_filename) as f:
			results = json.load(f)
	else:
		results = []
	
	log_filename = f'{base_filename}.log'
	if os.path.isfile(log_filename):
		log_file = open(log_filename, 'a')
	else:
		log_file = open(log_filename, 'w')
	
	completion_times = []
	
	for task in tasks:
		author1 = task['author1']
		author2 = task['author2']
		title1 = task['title1']
		title2 = task['title2']
		
		if any(result['author1'] == author1 and result['author2'] == author2 and result['title1'] == title1 and result['title2'] == title2 for result in results):
			continue

		start_time = time.time()
		
		ngrams1 = extract_ngram_vectors(os.path.join(file_storage, f'{author1} - {title1}.txt'))
		ngrams2 = extract_ngram_vectors(os.path.join(file_storage, f'{author2} - {title2}.txt'))

		num_batches = 0
		result = 0.
		try:
			for i in range(0, len(ngrams1), max_number_ngrams_per_batch):
				for j in range(0, len(ngrams2), max_number_ngrams_per_batch):
					result += compute_cosine(
						cp.asarray(ngrams1[i:i+max_number_ngrams_per_batch]),
						cp.asarray(ngrams2[j:j+max_number_ngrams_per_batch])
					)
					num_batches += 1

			result /= num_batches
		except Exception as e:
			result = -100.
			traceback.print_exc(file=log_file)

		end_time = time.time()
		completion_times.append(end_time - start_time)
		average_completion_time = sum(completion_times) / len(completion_times)

		log_file.write(f'''
========================
{time.ctime()}
{author1} - {title1} vs {author2} - {title2}
Took {end_time - start_time} seconds, average so far: {average_completion_time}
''')
		if result < -2.:
			log_file.write(f'Error: {result}\n========================\n')
		else:
			log_file.write(f'Result: {result}\n========================\n')

		results.append({
			'author1': author1,
			'author2': author2,
			'title1': title1,
			'title2': title2,
			'result': result
		})
		update_results(result_filename, results)

	log_file.close()


if __name__ == '__main__':
	main(sys.argv[1], int(sys.argv[2]))
