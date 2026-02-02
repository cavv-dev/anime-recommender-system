import json
import pandas as pd


def process_anime_data():
    print("Loading anime data...")

    with open('anilist_anime_data.json', 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} anime records.")

    cleaned_rows = []

    for entry in raw_data:
        anime_id = entry.get('id')
        genres = entry.get('genres')
        tags = entry.get('tags')

        if not all((anime_id, genres, tags)):
            continue

        row = {
            'entry_id': anime_id
        }

        for genre in genres:
            row['genre_' + genre] = 1

        for t in tags:
            row['tag_' + t['name']] = 1

        cleaned_rows.append(row)

    df = pd.DataFrame(cleaned_rows)

    df = df.fillna(0)

    print(f"Cleaned anime data shape: {df.shape}")

    df.to_csv('anime.csv', index=False)

    print("Saved anime.csv")


def process_users_data():
    print("Loading valid anime IDs...")
    anime_df = pd.read_csv('anime.csv')
    valid_anime_ids = set(anime_df['entry_id'].unique())

    print("Loading users data...")
    with open('anilist_users_data.json', 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} user records.")

    ratings_list = []

    for user in raw_data:
        user_id = user.get('id')
        media_list = user.get('mediaList')
        lists = media_list.get('lists')

        if not all((user_id, media_list, lists)):
            continue

        user_entries = []
        raw_scores = []

        has_entries = False
        for user_list in lists:
            entries = user_list.get('entries', [])
            for entry in entries:
                media_id = entry.get('mediaId')
                if not media_id:
                    continue

                if media_id not in valid_anime_ids:
                    continue

                score = entry.get('score')
                if not score > 0:
                    continue

                status = entry.get('status')
                if status == 'PLANNING':
                    continue

                user_entries.append({
                    'user_id': user_id,
                    'entry_id': media_id,
                    'score': score
                })

                raw_scores.append(score)
                has_entries = True

        if not has_entries:
            continue

        if len(user_entries) < 10:
            continue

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

        liked_values = []
        for entry in user_entries:
            if ((entry['score'] / scale) * 100) >= 70:
                entry['liked'] = 1
            else:
                entry['liked'] = 0
            liked_values.append(entry['liked'])
            entry.pop('score')

        if liked_values.count(1) < 7 or liked_values.count(0) < 7:
            continue

        for entry in user_entries:
            ratings_list.append(entry)

    print(f"Total ratings extracted: {len(ratings_list)}")

    df = pd.DataFrame(ratings_list)

    df.to_csv('ratings.csv', index=False)

    print("Saved ratings.csv")


process_anime_data()
process_users_data()
