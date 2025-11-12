# Staging Environment Configuration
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
  environment    = "staging"
  aws_region     = var.aws_region
  project_name   = "${var.project_name}-staging"
  
  # Staging instance configuration
  instance_type    = "t3.medium"  # Medium instance for staging
  key_pair_name    = var.key_pair_name
  root_volume_size = 40

  # TTL settings for staging
  initial_clips_ttl_days = 5     # Medium TTL for staging
  clip_metadata_ttl_days = 14    # Medium TTL for staging
  
  # Network configuration
  vpc_cidr           = "10.20.0.0/16"    # Different CIDR for staging
  public_subnet_cidr = "10.20.1.0/24"
  allowed_ssh_cidr   = var.allowed_ssh_cidr

  # CloudWatch configuration
  log_retention_days = 14  # Medium retention for staging
}