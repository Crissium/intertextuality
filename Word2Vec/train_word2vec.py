import os
import time
from gensim.models import Word2Vec
from multiprocessing import Process
from utils import OTACorpus


vocab_min_count = 2
vector_size_choices = [500]
# window_size_choices = [3]
window_size = 3
save_interval = 1
epochs_choices = list(range(40, 55, save_interval))
output_dir = 'Models'


def train(vector_size, window_size, epochs):
	timestamp = time.strftime('%Y%m%d-%H%M%S')
	filename = f'Word2Vec-{vector_size}-{window_size}-{epochs}-{timestamp}.model'
	for existing_model in os.listdir(output_dir):
		if existing_model.startswith(f'Word2Vec-{vector_size}-{window_size}-{epochs}'):
			return

	corpus = OTACorpus('../OTA/Tokenised')

	# Check if there's already a model trained with the same parameters but fewer epochs, and if so, continue training
	for existing_model in os.listdir(output_dir):
		if existing_model.startswith(f'Word2Vec-{vector_size}-{window_size}-{epochs - save_interval}') and existing_model.endswith('.model'):
			print(f'{time.ctime()}: Continuing training Word2Vec model {existing_model} with {epochs} epochs')
			model = Word2Vec.load(os.path.join(output_dir, existing_model))
			model.train(corpus, total_examples=model.corpus_count, epochs=save_interval)
			model.save(os.path.join(output_dir, filename))
			return

	print(f'{time.ctime()}: Training Word2Vec model with vector_size={vector_size}, window_size={window_size}, epochs={epochs}')
	model = Word2Vec(
		sentences=corpus,
		min_count=vocab_min_count,
		vector_size=vector_size,
		window=window_size,
		epochs=epochs,
		workers=64
	)
	model.save(os.path.join(output_dir, filename))


# choices = [(vector_size, window_size, epochs) for vector_size in vector_size_choices for window_size in window_size_choices for epochs in epochs_choices]
# for choice in choices:
# 	train(*choice)

def train_with_vector_size(vector_size):
	for epochs in epochs_choices:
		train(vector_size, window_size, epochs)


processes = [Process(target=train_with_vector_size, args=(vector_size,)) for vector_size in vector_size_choices]
for process in processes:
	process.start()
for process in processes:
	process.join()
