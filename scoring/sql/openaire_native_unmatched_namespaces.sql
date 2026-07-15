WITH unmatched AS (
  SELECT f.id
  FROM `{{FROZEN_TABLE}}` AS f
  LEFT JOIN `{{SOURCE_TABLE}}` AS n
    ON n.id = f.id
  WHERE n.id IS NULL
)
SELECT
  COALESCE(NULLIF(SPLIT(id, '::')[SAFE_OFFSET(0)], ''), '(no namespace)')
    AS id_namespace,
  COUNT(*) AS unmatched_count
FROM unmatched
GROUP BY id_namespace
ORDER BY unmatched_count DESC, id_namespace
LIMIT 30
