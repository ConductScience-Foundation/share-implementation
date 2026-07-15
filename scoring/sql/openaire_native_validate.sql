WITH
frozen AS (
  SELECT id
  FROM `{{FROZEN_TABLE}}`
),
native_ids AS (
  SELECT id
  FROM `{{SOURCE_TABLE}}`
)
SELECT
  (SELECT COUNT(*) FROM frozen) AS frozen_row_count,
  (SELECT COUNT(DISTINCT id) FROM frozen) AS frozen_distinct_id_count,
  (SELECT COUNTIF(id IS NULL OR id = '') FROM frozen) AS frozen_invalid_id_count,
  (SELECT COUNTIF(id IS NOT NULL AND NOT REGEXP_CONTAINS(id, r'^[\x00-\x7F]+$')) FROM frozen)
    AS frozen_non_ascii_id_count,
  (SELECT COUNT(*) FROM native_ids) AS native_row_count,
  (SELECT COUNT(DISTINCT id) FROM native_ids) AS native_distinct_id_count,
  (SELECT COUNTIF(id IS NULL OR id = '') FROM native_ids) AS native_invalid_id_count
