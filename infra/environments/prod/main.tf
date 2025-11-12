# Production Environment Configuration
terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

module "viral_clip_infrastructure" {
  source = "../.."

  # Environment specific variables
  environment    = "prod"
  aws_region     = var.aws_region
  project_name   = var.project_name  # No suffix for production
  
  # Production instance configuration
  instance_type    = var.instance_type  # Use variable for flexibility
  key_pair_name    = var.key_pair_name
  root_volume_size = 100  # Larger storage for production

  # TTL settings for production
  initial_clips_ttl_days = var.initial_clips_ttl_days
  clip_metadata_ttl_days = var.clip_metadata_ttl_days
  
  # Network configuration
  vpc_cidr           = var.vpc_cidr
  public_subnet_cidr = var.public_subnet_cidr
  allowed_ssh_cidr   = var.allowed_ssh_cidr

  # CloudWatch configuration
  log_retention_days = var.log_retention_days
}