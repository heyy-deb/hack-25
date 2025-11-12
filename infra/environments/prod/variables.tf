variable "aws_region" {
  description = "AWS region for resources"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Project name"
  type        = string
  default     = "viral-clip-generation"
}

variable "instance_type" {
  description = "EC2 instance type for production"
  type        = string
  default     = "t3.large"
}

variable "key_pair_name" {
  description = "EC2 Key Pair name"
  type        = string
  default     = "viral-clip-generation-prod-key"
}

variable "initial_clips_ttl_days" {
  description = "TTL for initial-clips folder in days"
  type        = number
  default     = 7
}

variable "clip_metadata_ttl_days" {
  description = "TTL for clip-metadata-table in days"
  type        = number
  default     = 30
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "public_subnet_cidr" {
  description = "CIDR block for public subnet"
  type        = string
  default     = "10.0.1.0/24"
}

variable "allowed_ssh_cidr" {
  description = "CIDR block allowed for SSH access"
  type        = string
  default     = "0.0.0.0/0"  # MUST be restricted in production
}

variable "log_retention_days" {
  description = "Number of days to retain logs in CloudWatch"
  type        = number
  default     = 90  # Longer retention for production
}