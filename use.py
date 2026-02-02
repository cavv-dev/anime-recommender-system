import argparse
import json
import os
import sys
import requests
import pandas as pd
from recommender import Recommender

CACHE_FILE = 'user_cache.json'


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, 'w') as f:
        json.dump(cache, f)


def fetch_user_list(username):
    query = """
    query ($username: String) {
        MediaListCollection(userName: $username, type: ANIME) {
            lists {
                entries {
                    mediaId
                    score
                    status
                }
            }
        }
    }
    """
    variables = {'username': username}

    try:
        response = requests.post('https://graphql.anilist.co', json={
                                 'query': query, 'variables': variables})
        if response.status_code == 200:
            return response.json()
        elif response.status_code == 404:
            print(f"User '{username}' not found on AniList.")
            sys.exit(1)
        else:
            print(f"Error fetching user list: {response.status_code}")
            sys.exit(1)
    except Exception as e:
        print(f"Network error: {e}")
        sys.exit(1)


def get_anime_metadata():
    with open('anilist_anime_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    metadata = {}
    for entry in data:
        title = entry.get('title', {}).get(
            'english') or entry.get('title', {}).get('romaji')
        metadata[entry['id']] = title
    return metadata


def get_anime_features():
    df = pd.read_csv('anime.csv')
    df.set_index('entry_id', inplace=True)
    return df


def process_user_data(user_data):
    lists = user_data.get('data', {}).get(
        'MediaListCollection', {}).get('lists', [])

    user_entries = []
    raw_scores = []

    for user_list in lists:
        for entry in user_list.get('entries', []):
            media_id = entry.get('mediaId')
            score = entry.get('score')
            status = entry.get('status')

            if not score or score <= 0:
                continue

            if status == 'PLANNING':
                continue

            user_entries.append({'id': media_id, 'score': score})
            raw_scores.append(score)

    if not raw_scores:
        return [], []

    max_score = max(raw_scores)

    if max_score <= 3:
        scale = 3
    elif max_score <= 5:
        scale = 5
    elif max_score <= 10:
        scale = 10
    elif max_score <= 20:
        scale = 20
    else:
        scale = 100

    entry_ids = []
    labels = []

    for entry in user_entries:
        liked = 1 if ((entry['score'] / scale) * 100) >= 70 else 0
        entry_ids.append(entry['id'])
        labels.append(liked)

    return entry_ids, labels


def get_all_user_anime_ids(user_data):
    lists = user_data.get('data', {}).get(
        'MediaListCollection', {}).get('lists', [])
    seen = set()
    for user_list in lists:
        for entry in user_list.get('entries', []):
            media_id = entry.get('mediaId')
            if media_id:
                seen.add(media_id)
    return seen


parser = argparse.ArgumentParser()
parser.add_argument('username')
args = parser.parse_args()

cache = load_cache()

if args.username in cache:
    user_data = cache[args.username]
else:
    user_data = fetch_user_list(args.username)
    cache[args.username] = user_data
    save_cache(cache)

features_df = get_anime_features()

entry_ids, labels = process_user_data(user_data)

recommender = Recommender(features_df)
recommender.train(entry_ids, labels)

recommendations = recommender.get_recommendations()

seen_ids = get_all_user_anime_ids(user_data)

metadata = get_anime_metadata()

n = 15

print(f"Recommended anime for user '{args.username}'")
i = 1
for anime_id in recommendations:
    title = metadata.get(anime_id)
    if anime_id in seen_ids:
        continue
    print(f"{i}. {title}")
    i += 1
    if i > n:
        break
