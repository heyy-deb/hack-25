variable "aws_region" {
  description = "AWS region for resources"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Base project name"
  type        = string
  default     = "viral-clip-generation"
}

variable "key_pair_name" {
  description = "EC2 Key Pair name"
  type        = string
  default     = "viral-clip-generation-staging-key"
}

variable "allowed_ssh_cidr" {
  description = "CIDR block allowed for SSH access"
  type        = string
  default     = "0.0.0.0/0"  # Should be restricted to your IP in real usage
}