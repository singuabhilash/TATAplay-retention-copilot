-- Subscriber count by plan
SELECT p.plan_name, COUNT(*) AS subscriber_count
FROM subscribers s
JOIN plans p ON p.plan_id = s.plan_id
GROUP BY p.plan_name
ORDER BY subscriber_count DESC;

-- Recharge status totals
SELECT status, COUNT(*) AS recharge_count, ROUND(SUM(amount_inr), 2) AS amount_inr
FROM recharges
GROUP BY status
ORDER BY recharge_count DESC;

-- Failed recharges in the observation window, ranked by subscriber
SELECT subscriber_id, COUNT(*) AS failed_recharges
FROM recharges
WHERE status = 'failed'
GROUP BY subscriber_id
ORDER BY failed_recharges DESC, subscriber_id
LIMIT 20;
