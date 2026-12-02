"""Download the latest data from FRED into data/bot.db.   Usage:  python update_data.py"""
from bot.data_layer import connect, update_all

if __name__ == "__main__":
    print("Updating data from FRED...")
    with connect() as conn:
        update_all(conn)
