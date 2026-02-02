import requests
import json
import time


def make_request(query, variables):
    while True:
        try:
            response = requests.post(
                'https://graphql.anilist.co', json={'query': query, 'variables': variables})

            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', 60)) + 1
                time.sleep(retry_after)
                continue

            remaining = response.headers.get('X-RateLimit-Remaining')
            if remaining and int(remaining) < 10:
                time.sleep(2)

            if response.status_code != 200:
                print(f"Error {response.status_code}")
                return None

            return response.json()
        except Exception as e:
            print(f"Exception: {e}")
            time.sleep(5)


def download_anime():
    print("Downloading anime data")

    anime_data = []
    page = 1

    query = """
        query ($page: Int, $perPage: Int) {
        Page (page: $page, perPage: $perPage) {
            pageInfo {
            hasNextPage
            }
            media(type: ANIME, sort: ID) {
            id
            title { romaji english }
            genres
            tags {
                name
            }
            }
        }
        }
    """

    while True:
        print(f"Fetching Anime Page {page}...")

        data = make_request(query, {'page': page, 'perPage': 20})

        if not data or 'errors' in data:
            break

        page_data = data['data']['Page']
        anime_data.extend(page_data['media'])

        if not page_data['pageInfo']['hasNextPage']:
            break
        page += 1

    with open('anilist_anime_data.json', 'w', encoding='utf-8') as f:
        json.dump(anime_data, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(anime_data)} anime.")


def download_users():
    print("\nDownloading users data")

    users_data = []
    page = 1
    collected_count = 0

    target_users = 15000

    user_query = """
        query ($page: Int, $perPage: Int) {
        Page(page: $page, perPage: $perPage) {
            pageInfo { hasNextPage }
            users(sort: ID) {
            id
            }
        }
        }
    """

    user_list_query = """
        query ($userId: Int) {
        MediaListCollection(userId: $userId, type: ANIME) {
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

    while collected_count < target_users:
        print(f"Fetching User Page {page} (Collected: {collected_count})...")

        data = make_request(user_query, {'page': page, 'perPage': 50})

        if not data or 'errors' in data:
            break

        page_data = data['data']['Page']
        users = page_data['users']

        if not users:
            break

        for user in users:
            if collected_count >= target_users:
                break

            list_data = make_request(
                user_list_query, {'userId': user['id']})

            if list_data and 'data' in list_data and 'MediaListCollection' in list_data['data']:
                collection = list_data['data']['MediaListCollection']
                if collection and 'lists' in collection and collection['lists']:
                    has_entries = False
                    for lst in collection['lists']:
                        if lst.get('entries'):
                            has_entries = True
                            break

                    if has_entries:
                        user['mediaList'] = collection
                        users_data.append(user)
                        collected_count += 1

        if not page_data['pageInfo']['hasNextPage']:
            break
        page += 1

    with open('anilist_users_data.json', 'w', encoding='utf-8') as f:
        json.dump(users_data, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(users_data)} users.")


download_anime()
download_users()
