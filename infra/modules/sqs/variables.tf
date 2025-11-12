variable "queue_name" {
  description = "Name of the SQS queue"
  type        = string
  default     = "movie-processer-queue"
}

variable "message_retention_seconds" {
  description = "Message retention period in seconds"
  type        = number
  default     = 1209600 # 14 days
}

variable "visibility_timeout_seconds" {
  description = "Visibility timeout in seconds"
  type        = number
  default     = 300 # 5 minutes
}

variable "max_receive_count" {
  description = "Maximum receive count before moving to DLQ"
  type        = number
  default     = 3
}

variable "s3_bucket_arn" {
  description = "ARN of the S3 bucket for event notifications"
  type        = string
}

variable "ec2_role_arn" {
  description = "ARN of the EC2 IAM role"
  type        = string
}

variable "tags" {
  description = "Tags to apply to SQS resources"
  type        = map(string)
  default     = {}
}