# Development Environment Configuration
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
  environment    = "dev"
  aws_region     = var.aws_region
  project_name   = "${var.project_name}-dev"
  
  # Development instance configuration
  instance_type    = "t3.micro"  # Smaller instance for dev
  key_pair_name    = var.key_pair_name
  root_volume_size = 30          # Smaller storage for dev

  # TTL settings for development
  initial_clips_ttl_days = 3     # Shorter TTL for dev
  clip_metadata_ttl_days = 7     # Shorter TTL for dev
  
  # Network configuration
  vpc_cidr           = "10.10.0.0/16"    # Different CIDR for dev
  public_subnet_cidr = "10.10.1.0/24"
  allowed_ssh_cidr   = var.allowed_ssh_cidr

  # CloudWatch configuration
  log_retention_days = 7  # Shorter retention for dev
}