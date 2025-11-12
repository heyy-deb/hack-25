output "bucket_id" {
  description = "ID of the S3 bucket"
  value       = aws_s3_bucket.viral_clip_bucket.id
}

output "bucket_arn" {
  description = "ARN of the S3 bucket"
  value       = aws_s3_bucket.viral_clip_bucket.arn
}

output "bucket_domain_name" {
  description = "Domain name of the S3 bucket"
  value       = aws_s3_bucket.viral_clip_bucket.bucket_domain_name
}