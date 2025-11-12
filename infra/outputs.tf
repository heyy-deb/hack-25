# S3 Outputs
output "s3_bucket_name" {
  description = "Name of the S3 bucket"
  value       = module.s3.bucket_id
}

output "s3_bucket_arn" {
  description = "ARN of the S3 bucket"
  value       = module.s3.bucket_arn
}

output "s3_bucket_domain_name" {
  description = "Domain name of the S3 bucket"
  value       = module.s3.bucket_domain_name
}

# DynamoDB Outputs
output "dynamodb_ai_response_table_name" {
  description = "Name of the ai-response-table"
  value       = module.dynamodb.ai_response_table_name
}

output "dynamodb_movie_meta_data_table_name" {
  description = "Name of the movie-meta-data-table"
  value       = module.dynamodb.movie_meta_data_table_name
}

output "dynamodb_clip_metadata_table_name" {
  description = "Name of the clip-metadata-table"
  value       = module.dynamodb.clip_metadata_table_name
}

# SQS Outputs
output "sqs_queue_name" {
  description = "Name of the movie processor queue"
  value       = module.sqs.queue_name
}

output "sqs_queue_url" {
  description = "URL of the movie processor queue"
  value       = module.sqs.queue_url
}

output "sqs_queue_arn" {
  description = "ARN of the movie processor queue"
  value       = module.sqs.queue_arn
}

# EC2 Outputs
output "ec2_instance_id" {
  description = "ID of the EC2 instance"
  value       = module.ec2.instance_id
}

output "ec2_instance_public_ip" {
  description = "Public IP address of the EC2 instance"
  value       = module.ec2.instance_public_ip
}

output "ec2_instance_public_dns" {
  description = "Public DNS name of the EC2 instance"
  value       = module.ec2.instance_public_dns
}

output "ec2_instance_private_ip" {
  description = "Private IP address of the EC2 instance"
  value       = module.ec2.instance_private_ip
}

# IAM Outputs
output "iam_role_arn" {
  description = "ARN of the EC2 IAM role"
  value       = module.iam.role_arn
}

output "iam_instance_profile_name" {
  description = "Name of the EC2 instance profile"
  value       = module.iam.instance_profile_name
}

# CloudWatch Outputs
output "cloudwatch_log_group_name" {
  description = "Name of the CloudWatch log group"
  value       = module.cloudwatch.log_group_name
}

output "cloudwatch_log_group_arn" {
  description = "ARN of the CloudWatch log group"
  value       = module.cloudwatch.log_group_arn
}

# VPC Outputs
output "vpc_id" {
  description = "ID of the VPC"
  value       = module.vpc.vpc_id
}

output "public_subnet_id" {
  description = "ID of the public subnet"
  value       = module.vpc.public_subnet_id
}

output "security_group_id" {
  description = "ID of the security group"
  value       = module.ec2.security_group_id
}

# Connection Information
output "ssh_connection_command" {
  description = "SSH command to connect to the EC2 instance"
  value       = "ssh -i ~/.ssh/${var.key_pair_name}.pem ec2-user@${module.ec2.instance_public_ip}"
}

# TTL Configuration Notes
output "ttl_configuration_notes" {
  description = "Notes about TTL configurations that need to be set"
  value = {
    initial_clips_ttl_days    = "Current setting: ${var.initial_clips_ttl_days} days (adjust in variables.tf)"
    clip_metadata_ttl_days    = "Current setting: ${var.clip_metadata_ttl_days} days (adjust in variables.tf)"
    s3_lifecycle_rule         = "Configured for initial-clips/ folder"
    dynamodb_ttl_attribute    = "TTL attribute 'ttl' is enabled on clip-metadata-table"
  }
}

# Environment Information
output "deployment_info" {
  description = "Information about the deployed environment"
  value = {
    environment = var.environment
    region      = var.aws_region
    project     = var.project_name
  }
}