-- Part A queries. Run from part_a_clean.py against data/tataplay.db.
-- Only successful recharges (status = 'success') are used unless a task says otherwise.

-- Q1: revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr)              AS revenue_inr,
       AVG(r.amount_inr)              AS avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: subscribers who never successfully recharged
-- The success filter sits in the JOIN condition (not WHERE) so that subscribers
-- with no successful recharge survive as NULL rows.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: ranking within a city
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total_inr
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT subscriber_id, city, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4: running total for one subscriber
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
