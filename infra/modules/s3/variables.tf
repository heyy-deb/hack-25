variable "bucket_name" {
  description = "Name of the S3 bucket"
  type        = string
}

variable "initial_clips_ttl_days" {
  description = "TTL for initial-clips folder in days"
  type        = number
  default     = 7
}

variable "ec2_role_arn" {
  description = "ARN of the EC2 IAM role"
  type        = string
}

variable "sqs_queue_arn" {
  description = "ARN of the SQS queue for notifications"
  type        = string
}

variable "sqs_queue_policy_dependency" {
  description = "Dependency for SQS queue policy"
  type        = any
  default     = null
}

variable "tags" {
  description = "Tags to apply to S3 resources"
  type        = map(string)
  default     = {}
}