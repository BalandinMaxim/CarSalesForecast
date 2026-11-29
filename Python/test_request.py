import requests

# ============================================
# НАСТРОЙКИ ЗАПРОСА
# ============================================

API_URL = "http://127.0.0.1:8000/forecast"

# Дата прогнозирования
FORECAST_DATE = "2026-05-02"

# Названия файлов
TABLE_PATH = "training.xlsx"

PRODUCTS_PATH = "products.json"

# ============================================
# ОТПРАВКА POST-ЗАПРОСА
# ============================================

def send_forecast_request():

    try:

        # Открываем файлы в бинарном режиме
        with open(TABLE_PATH, "rb") as table_file:

            with open(PRODUCTS_PATH, "rb") as products_file:

                files = {

                    "table_file": (
                        "training.xlsx",
                        table_file,
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    ),

                    "products_file": (
                        "products.json",
                        products_file,
                        "application/json"
                    )

                }

                data = {

                    "forecast_date": FORECAST_DATE

                }

                # Отправляем POST
                response = requests.post(

                    API_URL,

                    files=files,

                    data=data,

                    timeout=300

                )

        # ====================================
        # ОБРАБОТКА ОТВЕТА
        # ====================================

        print("=" * 50)

        print("КОД ОТВЕТА:", response.status_code)

        print("=" * 50)

        try:

            result = response.json()

            import json

            print(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    indent=4
                )
            )

        except ValueError:

            print(response.text)

        print("=" * 50)

    except requests.exceptions.ConnectionError:

        print(
            "Ошибка: не удалось подключиться к API. "
            "Проверьте, запущен ли сервер."
        )

    except FileNotFoundError as error:

        print(
            f"Ошибка: не найден файл {error.filename}"
        )

    except requests.exceptions.Timeout:

        print(
            "Ошибка: превышено время ожидания ответа API."
        )

    except requests.exceptions.RequestException as error:

        print(
            f"Ошибка выполнения запроса: {error}"
        )

# ============================================
# ЗАПУСК ТЕСТИРОВАНИЯ
# ============================================

if __name__ == "__main__":

    send_forecast_request()