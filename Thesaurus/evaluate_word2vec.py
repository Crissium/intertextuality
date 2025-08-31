import gc
import json
import os
import pickle
import time
from collections import defaultdict, deque
from gensim.models import Word2Vec


def is_near(graph: dict[str, list[str]], u: str, v: str, max_depth: int = 2) -> bool:
	if u == v:
		return True
	
	queue = deque([(u, 0)])
	visited = set()
	visited.add(u)

	while queue:
		node, depth = queue.popleft()
		if depth >= max_depth:
			continue

		for neighbour in graph[node]:
			if neighbour == v:
				return True

			if neighbour not in visited:
				visited.add(neighbour)
				queue.append((neighbour, depth + 1))
	
	return False


def evaluate_model(wv, graph: dict[str, list[str]], max_depth: int = 2) -> int:
	score = 0

	for word in graph:
		if word in wv:
			for similar_word, _ in wv.most_similar(word, topn=50):
				if similar_word in graph:
					if is_near(graph, word, similar_word, max_depth):
						score += 1

	return score


if __name__ == '__main__':
	with open('ThesaurusGraph.pickle', 'rb') as f:
		graph = pickle.load(f)
	
	vector_size_choices = [500]
	window_size_choices = [3]
	epochs_choices = list(range(40, 55, 1))

	scores = {
		(vector_size, window_size, epochs): 0
		for vector_size in vector_size_choices
		for window_size in window_size_choices
		for epochs in epochs_choices
	}
	best_score = 0
	best_params = None

	output_file = open('output.txt', 'a')

	model_storage_path = '../Vec/Models'
	for vector_size, window_size, epochs in scores:
		for filename in os.listdir(model_storage_path):
			if filename.startswith(f'Word2Vec-{vector_size}-{window_size}-{epochs}-') and filename.endswith('.model'):
				print(f'{time.ctime()}: Loading {vector_size}-{window_size}-{epochs}', file=output_file, flush=True)
				model = Word2Vec.load(os.path.join(model_storage_path, filename))
				wv = model.wv
				del model
				gc.collect()
				scores[(vector_size, window_size, epochs)] = evaluate_model(wv, graph)
				print(f'{time.ctime()}: Evaluated {vector_size}-{window_size}-{epochs}: {scores[(vector_size, window_size, epochs)]}', file=output_file)

				if scores[(vector_size, window_size, epochs)] > best_score:
					best_score = scores[(vector_size, window_size, epochs)]
					best_params = (vector_size, window_size, epochs)
				break

	print(f'Best score: {best_score} with {best_params}', file=output_file, flush=True)

	output_file.close()
	# with open('Word2VecScores.json', 'w') as f:
	# 	json.dump(scores, f, indent=4)
