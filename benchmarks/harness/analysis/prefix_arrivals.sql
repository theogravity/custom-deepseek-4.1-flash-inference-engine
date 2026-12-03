-- Round 46, UTC. Aggregate only. Old aliases identify the workload, not the engine.
-- Use the full request lifetime so streaming and queueing can only add candidates.
-- A 12,288-row checkpoint requires at least one further input token.
WITH records AS (
    SELECT "startTime" AS arrival, "endTime" AS finish, request_id,
           prompt_tokens > 12288 AS long_prompt,
           status,
           coalesce(messages::text, '') NOT IN ('', '{}', '[]', '""', 'null') AS saved_messages,
           coalesce(proxy_server_request::text, '') NOT IN ('', '{}', '[]', '""', 'null') AS saved_proxy_request,
           CASE WHEN model_group LIKE '% Rust%' THEN 'named Rust routes'
                WHEN "startTime" < TIMESTAMP '2026-11-24' THEN 'earlier Flash routes'
                ELSE 'later Flash routes' END AS cohort
    FROM "LiteLLM_SpendLogs"
    WHERE "startTime" >= TIMESTAMP '2026-11-09'
      AND "startTime" < TIMESTAMP '2026-12-03 00:30'
      AND model_group IN ('DeepSeek V4.1 Flash','DeepSeek V4.1 Flash (openai)',
                          'DeepSeek V4.1 Flash (deepseek)','DeepSeek V4.1 Flash Rust',
                          'DeepSeek V4.1 Flash Rust (openai)','DeepSeek V4.1 Flash Rust (deepseek)')
      AND metadata->>'user_agent' ~ '^(pi/|omp/|claude-cli/|codex_exec/)'
), calls AS (
    SELECT cohort, arrival, finish, long_prompt, request_id FROM records
    WHERE status = 'success' AND finish > arrival
), windows AS (
    SELECT *, max(finish) OVER previous AS previous_end,
           max(finish) FILTER (WHERE long_prompt) OVER previous AS previous_long_end
    FROM calls
    WINDOW previous AS (PARTITION BY cohort ORDER BY arrival, request_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
), cohorts(cohort) AS (
    VALUES ('earlier Flash routes'), ('later Flash routes'), ('named Rust routes')
), totals AS (
    SELECT cohort, count(arrival) AS calls, count(*) FILTER (WHERE long_prompt) AS long_calls,
           count(*) FILTER (WHERE arrival < previous_end) AS overlapping_arrivals,
           count(*) FILTER (WHERE long_prompt AND arrival < previous_long_end) AS long_overlapping_arrivals
    FROM cohorts LEFT JOIN windows USING (cohort)
    GROUP BY cohort
)
SELECT json_build_object(
    'agent_records_including_errors', count(*),
    'records_with_saved_messages', count(*) FILTER (WHERE saved_messages),
    'records_with_saved_proxy_request', count(*) FILTER (WHERE saved_proxy_request),
    'columns', ARRAY['calls', 'long_calls', 'overlapping_arrivals', 'long_overlapping_arrivals'],
    'successful_agent_arrivals', (SELECT json_object_agg(cohort, ARRAY[calls, long_calls,
                                    overlapping_arrivals, long_overlapping_arrivals] ORDER BY cohort) FROM totals)
)
FROM records;
