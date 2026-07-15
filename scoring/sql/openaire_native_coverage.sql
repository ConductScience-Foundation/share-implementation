WITH joined AS (
  SELECT
    f.id AS frozen_id,
    n.id AS native_id,
    n.bestAccessRight,
    n.embargoEndDate,
    n.descriptions,
    n.instances,
    n.subjects,
    n.authors
  FROM `{{FROZEN_TABLE}}` AS f
  LEFT JOIN `{{SOURCE_TABLE}}` AS n
    ON n.id = f.id
)
SELECT
  COUNT(*) AS joined_row_count,
  COUNTIF(native_id IS NOT NULL) AS matched_native_count,
  COUNTIF(native_id IS NULL) AS unmatched_frozen_count,
  COUNTIF(
    JSON_VALUE(bestAccessRight, '$.scheme') = @coar_access_scheme
    AND JSON_VALUE(bestAccessRight, '$.code') IN UNNEST(@coar_access_codes)
  ) AS best_coar_access_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(instances), [])) AS instance
      WHERE JSON_VALUE(instance, '$.accessRight.scheme') = @coar_access_scheme
        AND JSON_VALUE(instance, '$.accessRight.code') IN UNNEST(@coar_access_codes)
    )
  ) AS instance_coar_access_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(instances), [])) AS instance
      WHERE NULLIF(TRIM(JSON_VALUE(instance, '$.license')), '') IS NOT NULL
    )
  ) AS explicit_license_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(instances), [])) AS instance
      WHERE LOWER(REGEXP_REPLACE(TRIM(JSON_VALUE(instance, '$.license')), r'\s+', ' '))
        IN UNNEST(@recognized_license_values)
    )
  ) AS recognized_license_candidate_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(descriptions), [])) AS description
      WHERE LENGTH(
        TRIM(
          REGEXP_REPLACE(
            REGEXP_REPLACE(COALESCE(JSON_VALUE(description, '$'), ''), r'<[^>]+>', ' '),
            r'\s+',
            ' '
          )
        )
      ) >= 100
    )
  ) AS substantive_description_candidate_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(subjects), [])) AS subject
      WHERE JSON_VALUE(subject, '$.subject.scheme') IN UNNEST(@controlled_subject_schemes)
        AND NULLIF(TRIM(JSON_VALUE(subject, '$.subject.value')), '') IS NOT NULL
    )
  ) AS controlled_subject_candidate_count,
  COUNTIF(
    EXISTS (
      SELECT 1
      FROM UNNEST(IFNULL(JSON_QUERY_ARRAY(authors), [])) AS author
      WHERE LOWER(JSON_VALUE(author, '$.pid.id.scheme')) IN UNNEST(@person_pid_schemes)
        AND NULLIF(TRIM(JSON_VALUE(author, '$.pid.id.value')), '') IS NOT NULL
    )
  ) AS contributor_pid_candidate_count,
  COUNTIF(NULLIF(TRIM(embargoEndDate), '') IS NOT NULL) AS embargo_end_date_count,
  COUNTIF(JSON_TYPE(bestAccessRight) NOT IN ('object', 'null')) AS malformed_best_access_count,
  COUNTIF(JSON_TYPE(instances) NOT IN ('array', 'null')) AS malformed_instances_count,
  COUNTIF(JSON_TYPE(descriptions) NOT IN ('array', 'null')) AS malformed_descriptions_count,
  COUNTIF(JSON_TYPE(subjects) NOT IN ('array', 'null')) AS malformed_subjects_count,
  COUNTIF(JSON_TYPE(authors) NOT IN ('array', 'null')) AS malformed_authors_count
FROM joined
