# coding: utf-8


import sys
from python_environment_check import check_packages
import os
import tarfile
import time
import urllib.request
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
import re
from nltk.stem.porter import PorterStemmer
import nltk
from nltk.corpus import stopwords
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score
import gzip
import re as regex
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.decomposition import LatentDirichletAllocation
import subprocess


# ============================================================
# Package version checks
# ============================================================


sys.path.insert(0, '..')


d = {
    'numpy': '2.4.6',
    'pandas': '2.2.3',
    'sklearn': '1.8.0',
    'nltk': '3.9.4',
}
check_packages(d)


# ============================================================
# Obtaining the IMDb movie review dataset
# ============================================================


source = 'http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz'
target = 'aclImdb_v1.tar.gz'

if os.path.exists(target):
    os.remove(target)


def reporthook(count, block_size, total_size):
    global start_time
    if count == 0:
        start_time = time.time()
        return
    duration = time.time() - start_time
    progress_size = int(count * block_size)
    progress_mb = progress_size / (1024.**2)
    speed = progress_mb / duration
    percent = count * block_size * 100. / total_size

    sys.stdout.write(f'\r{int(percent)}% | {progress_mb:.2f} MB '
                     f'| {speed:.2f} MB/s | {duration:.2f} sec')
    sys.stdout.flush()


data_dir_exists = os.path.isdir('aclImdb')
archive_exists = os.path.isfile(target)
if not data_dir_exists and not archive_exists:
    urllib.request.urlretrieve(source, target, reporthook)


if not os.path.isdir('aclImdb'):

    with tarfile.open(target, 'r:gz') as tar:
        tar.extractall(filter='data')


# ============================================================
# Preprocessing the movie dataset into more convenient format
# ============================================================


# change the `basepath` to the directory of the
# unzipped movie dataset

basepath = 'aclImdb'

labels = {'pos': 1, 'neg': 0}

n_files = 50000
processed = 0
update_interval = 5000

df = pd.DataFrame()
for s in ('test', 'train'):
    for label in ('pos', 'neg'):
        path = os.path.join(basepath, s, label)
        for file in sorted(os.listdir(path)):
            with open(os.path.join(path, file),
                      'r', encoding='utf-8') as infile:
                txt = infile.read()

            x = pd.DataFrame([[txt, labels[label]]],
                             columns=['review', 'sentiment'])
            df = pd.concat([df, x], ignore_index=True)

            processed += 1
            if processed % update_interval == 0 or processed == n_files:
                print(f'\rProcessed {processed}/{n_files} files',
                      end='', flush=True)

print()
df.columns = ['review', 'sentiment']

df = df.sample(frac=1, random_state=0).reset_index(drop=True)
df.to_csv('movie_data.csv', index=False, encoding='utf-8')

df = pd.read_csv('movie_data.csv', encoding='utf-8')

# the following is necessary on some computers:
df = df.rename(columns={'0': 'review', '1': 'sentiment'})

df.head(3)
df.shape


# ============================================================
# Transforming documents into feature vectors
# ============================================================


count = CountVectorizer()
docs = np.array([
        'The sun is shining',
        'The weather is sweet',
        'The sun is shining, the weather is sweet, '
        'and one and one is two'])


bag = count.fit_transform(docs)
print(count.vocabulary_)
print(bag.toarray())
sample_docs = ['the sun is shining', 'the weather is sweet']
settings = [
    ('Unigrams', (1, 1)),
    ('Bigrams', (2, 2)),
    ('Unigrams + bigrams', (1, 2)),
]

for label, ngram_range in settings:
    vectorizer = CountVectorizer(ngram_range=ngram_range)
    vectorizer.fit(sample_docs)
    print(label)
    for feature in vectorizer.get_feature_names_out():
        print(f'  {feature}')
    print()


# ============================================================
# Assessing word relevancy via term frequency-inverse document frequency
# ============================================================


np.set_printoptions(precision=2)

tfidf = TfidfTransformer(use_idf=True, 
                         norm='l2', 
                         smooth_idf=True)


print(tfidf.fit_transform(count.fit_transform(docs))
      .toarray())


tf_is = 3
n_docs = 3
idf_is = np.log((n_docs+1) / (3+1))
tfidf_is = tf_is * (idf_is + 1)
print(f'tf-idf of term "is" = {tfidf_is:.2f}')
tfidf = TfidfTransformer(use_idf=True, norm=None, smooth_idf=True)
raw_tfidf = tfidf.fit_transform(count.fit_transform(docs)).toarray()[-1]
raw_tfidf 
l2_tfidf = raw_tfidf / np.sqrt(np.sum(raw_tfidf**2))
l2_tfidf


# ============================================================
# Cleaning text data
# ============================================================


df.loc[0, 'review'][-50:]


def preprocessor(text):
    text = re.sub(r'<[^>]*>', '', text)
    emoticons = re.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)',
                           text)
    text = (re.sub(r'[\W]+', ' ', text.lower()) +
            ' '.join(emoticons).replace('-', ''))
    return text


preprocessor(df.loc[0, 'review'][-50:])
preprocessor('</a>This :) is :( a test :-)!')
df['review'] = df['review'].apply(preprocessor)


# ============================================================
# Processing documents into tokens
# ============================================================


#!uv add nltk
#!uv pip install nltk
#!pip install nltk

porter = PorterStemmer()


def tokenizer(text):
    return text.split()


def tokenizer_porter(text):
    return [porter.stem(word) for word in text.split()]


tokenizer('runners like running and thus they run')
tokenizer_porter('runners like running and thus they run')

nltk.download('stopwords')

stop = stopwords.words('english')
[w for w in tokenizer_porter('a runner likes running and runs a lot')
 if w not in stop]


# ============================================================
# Training a logistic regression model for document classification
# ============================================================


X_train = df.iloc[:25000]['review'].values
y_train = df.iloc[:25000]['sentiment'].values
X_test = df.iloc[25000:]['review'].values
y_test = df.iloc[25000:]['sentiment'].values

tfidf = TfidfVectorizer(strip_accents=None,
                        lowercase=False,
                        preprocessor=None,
                        token_pattern=None)

"""
param_grid = [{'vect__ngram_range': [(1, 1)],
               'vect__stop_words': [stop, None],
               'vect__tokenizer': [tokenizer, tokenizer_porter],
               'clf__l1_ratio': [1.0, 0.0],
               'clf__C': [1.0, 10.0, 100.0]},
              {'vect__ngram_range': [(1, 1)],
               'vect__stop_words': [stop, None],
               'vect__tokenizer': [tokenizer, tokenizer_porter],
               'vect__use_idf':[False],
               'vect__norm':[None],
               'clf__l1_ratio': [1.0, 0.0],
               'clf__C': [1.0, 10.0, 100.0]},
              ]


"""

small_param_grid = [{'vect__ngram_range': [(1, 1)],
                     'vect__stop_words': [None],
                     'vect__tokenizer': [tokenizer, tokenizer_porter],
                     'clf__l1_ratio': [0.0],
                     'clf__C': [1.0, 10.0]},
                    {'vect__ngram_range': [(1, 1)],
                     'vect__stop_words': [stop, None],
                     'vect__tokenizer': [tokenizer],
                     'vect__use_idf':[False],
                     'vect__norm':[None],
                     'clf__l1_ratio': [0.0],
                  'clf__C': [1.0, 10.0]},
              ]

lr_tfidf = Pipeline([('vect', tfidf),
                     ('clf', LogisticRegression(solver='liblinear'))])

gs_lr_tfidf = GridSearchCV(lr_tfidf, small_param_grid,
                           scoring='accuracy',
                           cv=5,
                           verbose=1,
                           n_jobs=-1)


gs_lr_tfidf.fit(X_train, y_train)
print(f'Best parameter set: {gs_lr_tfidf.best_params_}')
print(f'CV Accuracy: {gs_lr_tfidf.best_score_:.3f}')
clf = gs_lr_tfidf.best_estimator_
print(f'Test Accuracy: {clf.score(X_test, y_test):.3f}')


# ============================================================
# Start comment:
# ============================================================


np.random.seed(0)
np.set_printoptions(precision=6)
y = [np.random.randint(3) for i in range(25)]
X = (y + np.random.randn(25)).reshape(-1, 1)

cv5_idx = list(StratifiedKFold(n_splits=5, shuffle=False).split(X, y))
    
lr = LogisticRegression()
cross_val_score(lr, X, y, cv=cv5_idx)

lr = LogisticRegression()
gs = GridSearchCV(lr, {}, cv=cv5_idx, verbose=3).fit(X, y) 
gs.best_score_
lr = LogisticRegression()
cross_val_score(lr, X, y, cv=cv5_idx).mean()


# ============================================================
# Working with bigger data - online algorithms and out-of-core learning
# ============================================================


# This cell is not contained in the book but
# added for convenience so that the notebook
# can be executed starting here, without
# executing prior code in this notebook



if not os.path.isfile('movie_data.csv'):
    if not os.path.isfile('movie_data.csv.gz'):
        print('Please place a copy of the movie_data.csv.gz'
              'in this directory. You can obtain it by'
              'a) executing the code in the beginning of this'
              'notebook or b) by downloading it from GitHub:'
              'https://github.com/rasbt/machine-learning-book/'
              'blob/main/ch08/movie_data.csv.gz')
    else:
        with gzip.open('movie_data.csv.gz', 'rb') as in_f, \
                open('movie_data.csv', 'wb') as out_f:
            out_f.write(in_f.read())


# The `stop` is defined as earlier in this chapter
# Added it here for convenience, so that this section
# can be run as standalone without executing prior code
# in the directory
stop = stopwords.words('english')


def tokenizer(text):
    text = regex.sub(r'<[^>]*>', '', text)
    emoticons = regex.findall(r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)
    text = regex.sub(r'[\W]+', ' ', text.lower()) +\
        ' '.join(emoticons).replace('-', '')
    tokenized = [w for w in text.split() if w not in stop]
    return tokenized


def stream_docs(path):
    with open(path, 'r', encoding='utf-8') as csv:
        next(csv)  # skip header
        for line in csv:
            text, label = line[:-3], int(line[-2])
            yield text, label


next(stream_docs(path='movie_data.csv'))


def get_minibatch(doc_stream, size):
    docs, y = [], []
    try:
        for _ in range(size):
            text, label = next(doc_stream)
            docs.append(text)
            y.append(label)
    except StopIteration:
        return None, None
    return docs, y


vect = HashingVectorizer(decode_error='ignore', 
                         n_features=2**21,
                         preprocessor=None, 
                         token_pattern=None,
                         tokenizer=tokenizer)


clf = SGDClassifier(loss='log_loss', random_state=1)


doc_stream = stream_docs(path='movie_data.csv')
classes = np.array([0, 1])
n_batches = 45

for batch_idx in range(n_batches):
    X_train, y_train = get_minibatch(doc_stream, size=1000)
    if not X_train:
        break
    X_train = vect.transform(X_train)
    clf.partial_fit(X_train, y_train, classes=classes)

    print(f'\rProcessed {batch_idx + 1}/{n_batches} batches',
          end='', flush=True)

print()
X_test, y_test = get_minibatch(doc_stream, size=5000)
X_test = vect.transform(X_test)
print(f'Accuracy: {clf.score(X_test, y_test):.3f}')
clf = clf.partial_fit(X_test, y_test)


# ============================================================
# Latent Dirichlet Allocation with scikit-learn
# ============================================================


df = pd.read_csv('movie_data.csv', encoding='utf-8')

# the following is necessary on some computers:
df = df.rename(columns={'0': 'review', '1': 'sentiment'})

df.head(3)

count = CountVectorizer(stop_words='english',
                        max_df=.1,
                        max_features=5000)


X = count.fit_transform(df['review'].values)

lda = LatentDirichletAllocation(n_components=10,
                                random_state=123,
                                learning_method='batch')


X_topics = lda.fit_transform(X)
lda.components_.shape
n_top_words = 5
feature_names = count.get_feature_names_out()

for topic_idx, topic in enumerate(lda.components_):
    print(f'Topic {(topic_idx + 1)}:')
    print(' '.join([feature_names[i]
                    for i in topic.argsort()\
                        [:-n_top_words - 1:-1]]))


horror = X_topics[:, 5].argsort()[::-1]

for iter_idx, movie_idx in enumerate(horror[:3]):
    print(f'\nHorror movie #{(iter_idx + 1)}:')
    print(df['review'][movie_idx][:300], '...')


# ============================================================
# Summary
# ============================================================


subprocess.run([
    'python', '../.convert_notebook_to_script.py',
    '--input', 'ch08.ipynb',
    '--output', 'ch08.py',
], check=True)
