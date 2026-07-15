SELECT
  f.id AS frozen_source_id,
  n.id AS native_id,
  n.bestAccessRight,
  n.embargoEndDate,
  n.descriptions,
  n.instances,
  n.subjects,
  n.authors
FROM `{{FROZEN_TABLE}}` AS f
INNER JOIN `{{SOURCE_TABLE}}` AS n
  ON n.id = f.id
ORDER BY f.id ASC
