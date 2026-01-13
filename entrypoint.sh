# #!/bin/sh

# set -e

# DB_HOST="${POSTGRES_SERVER:-db}"
# DB_PORT="${POSTGRES_PORT:-5432}"

# echo "Waiting for PostgreSQL at $DB_HOST:$DB_PORT..."

# # 2. Vòng lặp check kết nối
# while ! nc -z "$DB_HOST" "$DB_PORT"; do
#   sleep 0.5
# done
# echo "PostgreSQL started"

# # 3. Chỉ chạy migration nếu biến RUN_MIGRATIONS = true
# if [ "$RUN_MIGRATIONS" = "true" ]; then
#     echo "Running Alembic Migrations..."
#     alembic upgrade head
# fi

# echo "Starting command: $@"
# exec "$@"

#!/bin/sh
set -e

DB_HOST="${POSTGRES_SERVER:-db}"
DB_PORT="${POSTGRES_PORT:-5432}"

echo "Waiting for PostgreSQL at ${DB_HOST}:${DB_PORT}..."

# Đợi DB tối đa ~60s
for i in $(seq 1 60); do
  if nc -z "$DB_HOST" "$DB_PORT"; then
    echo "PostgreSQL is available"
    break
  fi
  sleep 1
done

# Nếu sau 60s vẫn không connect được → fail container
if ! nc -z "$DB_HOST" "$DB_PORT"; then
  echo "ERROR: PostgreSQL not reachable at ${DB_HOST}:${DB_PORT}"
  exit 1
fi

echo "Starting command: $@"
exec "$@"
