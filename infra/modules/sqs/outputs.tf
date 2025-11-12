output "queue_name" {
  description = "Name of the SQS queue"
  value       = aws_sqs_queue.movie_processor_queue.name
}

output "queue_url" {
  description = "URL of the SQS queue"
  value       = aws_sqs_queue.movie_processor_queue.url
}

output "queue_arn" {
  description = "ARN of the SQS queue"
  value       = aws_sqs_queue.movie_processor_queue.arn
}

output "dlq_arn" {
  description = "ARN of the dead letter queue"
  value       = aws_sqs_queue.movie_processor_dlq.arn
}

output "queue_policy_dependency" {
  description = "Dependency for queue policy (used by S3 notifications)"
  value       = aws_sqs_queue_policy.movie_processor_queue_policy
}