-- Capstone Part 1 Task 1 - SQL traffic analysis
-- Database: traffic.db, table: traffic_raw (loaded from the CSV)

-- 1.1 Check the data is loaded correctly

-- Q1: how many rows
SELECT COUNT(*) AS total_rows FROM traffic_raw;

-- Q1b: look at the first 5 rows
SELECT * FROM traffic_raw LIMIT 5;

-- Q2: column names and data types
PRAGMA table_info(traffic_raw);

-- Q3: first and last date in the data
SELECT MIN(date_time) AS first_record, MAX(date_time) AS last_record FROM traffic_raw;

-- Q4: count missing values
-- note: in the CSV, holiday has the text "None" for normal days. pandas reads "None" as missing,
-- so it becomes NULL in SQLite. These are normal days, not missing data.
SELECT
    SUM(CASE WHEN holiday IS NULL THEN 1 ELSE 0 END)        AS holiday_nulls,
    SUM(CASE WHEN temp IS NULL THEN 1 ELSE 0 END)           AS temp_nulls,
    SUM(CASE WHEN weather_main IS NULL THEN 1 ELSE 0 END)   AS weather_nulls,
    SUM(CASE WHEN traffic_volume IS NULL THEN 1 ELSE 0 END) AS volume_nulls
FROM traffic_raw;

-- Q5: check duplicates
-- exact_duplicate_rows = rows that are fully the same
-- repeated_hour_rows   = rows with a date_time that already appears
SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM traffic_raw)) AS exact_duplicate_rows,
       COUNT(*) - COUNT(DISTINCT date_time)                                   AS repeated_hour_rows
FROM traffic_raw;

-- Helper view (one row for each hour)
-- some hours have more than 1 weather row but the traffic_volume is the same,
-- so group by date_time is used to avoid counting the same traffic twice.
-- temp = 0 K is a sensor error, so NULLIF changes it to NULL
DROP VIEW IF EXISTS traffic_hourly;
CREATE VIEW traffic_hourly AS
SELECT
    date_time,
    CAST(strftime('%Y', date_time) AS INTEGER) AS year,
    DATE(date_time)                            AS day,
    MAX(traffic_volume)                        AS traffic_volume,
    AVG(NULLIF(temp, 0))                       AS temp_k
FROM traffic_raw
GROUP BY date_time;

-- 1.2 Yearly traffic 2012 to 2017

-- Q6: total per year (raw rows vs one row per hour) and how much of the year has data
WITH raw_year AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           SUM(traffic_volume) AS raw_total
    FROM traffic_raw GROUP BY year
),
hourly_year AS (
    SELECT year,
           COUNT(*)            AS hours_recorded,
           SUM(traffic_volume) AS total_volume,
           AVG(traffic_volume) AS avg_hourly_volume
    FROM traffic_hourly GROUP BY year
)
SELECT h.year,
       r.raw_total,
       h.total_volume,
       h.hours_recorded,
       ROUND(100.0 * h.hours_recorded / ((julianday(printf('%d-12-31', h.year)) - julianday(printf('%d-01-01', h.year)) + 1) * 24), 1) AS pct_of_year_covered,
       ROUND(h.avg_hourly_volume, 0) AS avg_hourly_volume
FROM hourly_year h JOIN raw_year r USING (year)
WHERE h.year BETWEEN 2012 AND 2017
ORDER BY h.year;

-- Q7: change from the year before (LAG gets the previous year's value)
WITH yearly AS (
    SELECT year,
           SUM(traffic_volume) AS total_volume,
           AVG(traffic_volume) AS avg_hourly_volume
    FROM traffic_hourly
    WHERE year BETWEEN 2012 AND 2017
    GROUP BY year
)
SELECT year,
       total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY year) AS change_total,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY year))
             / LAG(total_volume) OVER (ORDER BY year), 1)     AS pct_change_total,
       CASE WHEN LAG(total_volume) OVER (ORDER BY year) IS NULL THEN '-'
            WHEN total_volume > LAG(total_volume) OVER (ORDER BY year) THEN 'Increase'
            ELSE 'Decrease' END                               AS direction,
       ROUND(avg_hourly_volume, 0)                            AS avg_hourly_volume,
       ROUND(100.0 * (avg_hourly_volume - LAG(avg_hourly_volume) OVER (ORDER BY year))
             / LAG(avg_hourly_volume) OVER (ORDER BY year), 1) AS pct_change_avg_hourly
FROM yearly
ORDER BY year;

-- Q8: which months have data in each year (to see the missing periods)
SELECT year,
       COUNT(DISTINCT strftime('%m', date_time)) AS months_with_data,
       GROUP_CONCAT(DISTINCT strftime('%m', date_time)) AS months
FROM traffic_hourly
WHERE year BETWEEN 2012 AND 2017
GROUP BY year;

-- 1.3 Temperature on New Year's Day and Labor Day (2015-2017)
-- the holiday column is only filled at 00:00, so the holiday dates are used instead

-- Q9: holiday dates that appear in the data
SELECT holiday, DATE(date_time) AS holiday_date
FROM traffic_raw
WHERE holiday IN ('New Years Day', 'Labor Day')
  AND strftime('%Y', date_time) IN ('2015', '2016', '2017')
GROUP BY holiday, holiday_date;

-- Q10: temperature and traffic on each holiday, compared with a normal day
-- (normal day = average of the same weekday in the same year)
WITH holiday_dates(holiday, year, day) AS (
    VALUES ('New Years Day', 2015, '2015-01-01'),
           ('New Years Day', 2016, '2016-01-01'),
           ('New Years Day', 2017, '2017-01-01'),
           ('New Years Day (observed)', 2017, '2017-01-02'),
           ('Labor Day',     2015, '2015-09-07'),
           ('Labor Day',     2016, '2016-09-05'),
           ('Labor Day',     2017, '2017-09-04')
),
holiday_stats AS (
    SELECT d.holiday, d.year, d.day,
           COUNT(t.date_time)                 AS hours_recorded,
           ROUND(AVG(t.temp_k) - 273.15, 1)   AS avg_temp_c,
           ROUND(MIN(t.temp_k) - 273.15, 1)   AS min_temp_c,
           ROUND(MAX(t.temp_k) - 273.15, 1)   AS max_temp_c,
           ROUND(AVG(t.traffic_volume), 0)    AS avg_hourly_traffic
    FROM holiday_dates d
    LEFT JOIN traffic_hourly t ON t.day = d.day
    GROUP BY d.holiday, d.year, d.day
),
weekday_avg AS (
    SELECT year, strftime('%w', date_time) AS weekday,
           ROUND(AVG(traffic_volume), 0) AS normal_hourly_traffic
    FROM traffic_hourly GROUP BY year, weekday
)
SELECT h.holiday, h.year, h.day,
       CASE strftime('%w', h.day) WHEN '0' THEN 'Sun' WHEN '1' THEN 'Mon' WHEN '2' THEN 'Tue'
            WHEN '3' THEN 'Wed' WHEN '4' THEN 'Thu' WHEN '5' THEN 'Fri' ELSE 'Sat' END AS weekday,
       h.hours_recorded, h.avg_temp_c, h.min_temp_c, h.max_temp_c,
       ROUND(h.avg_temp_c - LAG(h.avg_temp_c) OVER (PARTITION BY h.holiday ORDER BY h.year), 1) AS temp_change_vs_prev_year_c,
       h.avg_hourly_traffic,
       w.normal_hourly_traffic,
       ROUND(100.0 * (h.avg_hourly_traffic - w.normal_hourly_traffic) / w.normal_hourly_traffic, 1) AS traffic_vs_normal_pct
FROM holiday_stats h
LEFT JOIN weekday_avg w ON w.year = h.year AND w.weekday = strftime('%w', h.day)
ORDER BY h.holiday LIKE 'Labor%', h.day;
