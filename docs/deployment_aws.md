# AWS Single-EC2 + Private S3 Deployment & Teardown Guide

> **Important:** Zero cloud resources have been created by this repository. Before provisioning anything, set an AWS Billing Alarm in `us-east-1` and verify current AWS pricing and Free Tier eligibility in the AWS Pricing Calculator.

## 1. Architecture & Instance Sizing
- **Compute:** One EC2 instance running Docker Compose (`api`, `worker`, `postgres`, `redis`, `frontend`, plus Caddy/Nginx HTTPS reverse proxy).
- **Instance sizing basis:** Worker `mem_limit` in `docker-compose.yml` is `2 GB` (`WORKER_MAX_MEMORY_MB=2048`) alongside PostgreSQL, Redis, and FastAPI. Once `ml/results/onnx_benchmark.json` is recorded for your trained weights, confirm `peak_rss_mb` fits well inside `2 GB`. Recommended baseline: **`t3.medium` (2 vCPU, 4 GB RAM)** or **`t3.large` (2 vCPU, 8 GB RAM)** with `30 GB gp3` EBS.
- **Networking:** Security Group exposes **only ports `80` and `443`** publicly (redirecting `80 -> 443` via Caddy/Nginx + Let's Encrypt). Postgres (`5432`), Redis (`6379`), API (`8000`), and frontend (`8080`) stay private to the Docker network / localhost.

## 2. Private S3 Bucket Setup
1. Create a private S3 bucket (e.g., `deepfake-capstone-uploads-<account>`).
2. Enable **Block all public access**.
3. Enable default server-side encryption (**SSE-S3 / AES-256** or SSE-KMS).
4. Set an **S3 Lifecycle Rule** to expire objects under `uploads/` and `derived/` after **1 day (24 hours)**.
5. Set **Bucket CORS** strictly to your HTTPS frontend domain (`https://app.yourdomain.com`) allowing `POST`, `PUT`, `GET`, `HEAD` for presigned uploads and playback.
   - *Why private S3 still allows browser uploads:* The API generates a short-lived (300s) size-bounded presigned POST (`content-length-range`) using the EC2 IAM role, so the user's browser uploads directly to S3 without public bucket access or embedded AWS keys.

## 3. Least-Privilege IAM Instance Role
Attach an EC2 instance profile with permissions scoped ONLY to your bucket and CloudWatch Logs:
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::deepfake-capstone-uploads-<account>",
        "arn:aws:s3:::deepfake-capstone-uploads-<account>/uploads/*",
        "arn:aws:s3:::deepfake-capstone-uploads-<account>/derived/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "*"
    }
  ]
}
```
Do NOT configure static `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` on EC2; `boto3` reads temporary IMDSv2 credentials automatically when `S3_ENDPOINT_URL` is omitted/blank for real AWS S3.

## 4. HTTPS, Backups & CloudWatch Logs
- **HTTPS Reverse Proxy (Caddy example):**
  ```caddyfile
  app.yourdomain.com {
      reverse_proxy localhost:3000
  }
  api.yourdomain.com {
      reverse_proxy localhost:8000
  }
  ```
- **Database Backups:** Cron `docker compose exec -T postgres pg_dump -U $POSTGRES_USER $POSTGRES_DB | gzip > /var/backups/pg_$(date +%F).sql.gz` (and optionally sync encrypted backups to a separate private S3 `backups/` prefix).
- **24h Object/DB Cleanup Cron:** `0 * * * * cd /opt/deepfake-capstone && docker compose exec -T api python -m backend.app.worker.cleanup_cli`.
- **CloudWatch Logs:** Configure Docker `awslogs` logging driver or CloudWatch Agent shipping container logs to `/deepfake-capstone/prod`.

## 5. Rough Monthly Cost Estimate (Verify Current AWS Pricing!)
*Estimates below are illustrative `us-east-1` on-demand approximations; verify current rates & Free Tier eligibility before launching:*
- `t3.medium` on-demand (~730 hrs): ~\$30/month (or `t3.large`: ~\$60/month)
- `30 GB gp3` EBS volume: ~\$2.40/month
- Private S3 storage + requests (with 24h lifecycle expiry): < \$1–2/month for demo traffic
- CloudWatch Logs (<5 GB/month) + outbound data transfer: ~\$1–5/month
- **Estimated Total:** ~**\$35–\$70/month** depending on instance size and traffic.

## 6. Teardown Checklist
1. Stop and remove containers & volumes on EC2: `docker compose down -v`.
2. Empty and delete the private S3 bucket (and backup bucket if created).
3. Terminate the EC2 instance and confirm its EBS volume is deleted (`DeleteOnTermination`).
4. Delete the IAM instance profile/role, Security Group, Elastic IP (if allocated), and CloudWatch Log Group.
5. Verify in AWS Billing Console that active EC2, EBS, S3, and CloudWatch charges are `$0.00`/terminated.
