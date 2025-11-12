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

# Data sources
data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

# Common tags
locals {
  common_tags = {
    Project     = var.project_name
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

# VPC Module
module "vpc" {
  source = "./modules/vpc"

  project_name        = var.project_name
  vpc_cidr           = var.vpc_cidr
  public_subnet_cidr = var.public_subnet_cidr
  tags               = local.common_tags
}

# CloudWatch Module
module "cloudwatch" {
  source = "./modules/cloudwatch"

  log_group_name     = "/ec2/${var.project_name}-service"
  log_retention_days = var.log_retention_days
  tags               = local.common_tags
}

# DynamoDB Module
module "dynamodb" {
  source = "./modules/dynamodb"

  ai_response_table_name     = "${var.project_name}-ai-response-table"
  movie_meta_data_table_name = "${var.project_name}-movie-meta-data-table"
  clip_metadata_table_name   = "${var.project_name}-clip-metadata-table"
  clip_metadata_ttl_days     = var.clip_metadata_ttl_days
  tags                       = local.common_tags
}

# IAM Module
module "iam" {
  source = "./modules/iam"

  role_name                  = "${var.project_name}-ec2-role"
  instance_profile_name      = "${var.project_name}-ec2-profile"
  s3_bucket_arn             = module.s3.bucket_arn
  dynamodb_table_arns       = module.dynamodb.all_table_arns
  sqs_queue_arns            = [module.sqs.queue_arn, module.sqs.dlq_arn]
  cloudwatch_log_group_arn  = module.cloudwatch.log_group_arn
  tags                      = local.common_tags
}

# SQS Module
module "sqs" {
  source = "./modules/sqs"

  queue_name                 = "${var.project_name}-movie-processer-queue"
  message_retention_seconds  = var.sqs_message_retention_seconds
  visibility_timeout_seconds = var.sqs_visibility_timeout_seconds
  max_receive_count         = var.sqs_max_receive_count
  s3_bucket_arn             = module.s3.bucket_arn
  ec2_role_arn              = module.iam.role_arn
  tags                      = local.common_tags
}

# S3 Module
module "s3" {
  source = "./modules/s3"

  bucket_name                   = var.project_name
  initial_clips_ttl_days       = var.initial_clips_ttl_days
  ec2_role_arn                 = module.iam.role_arn
  sqs_queue_arn                = module.sqs.queue_arn
  sqs_queue_policy_dependency  = module.sqs.queue_policy_dependency
  tags                         = local.common_tags
}

# EC2 Module
module "ec2" {
  source = "./modules/ec2"

  project_name               = var.project_name
  instance_type             = var.instance_type
  key_pair_name             = var.key_pair_name
  vpc_id                    = module.vpc.vpc_id
  subnet_id                 = module.vpc.public_subnet_id
  iam_instance_profile_name = module.iam.instance_profile_name
  log_group_name            = module.cloudwatch.log_group_name
  aws_region                = var.aws_region
  allowed_ssh_cidr          = var.allowed_ssh_cidr
  root_volume_size          = var.root_volume_size
  tags                      = local.common_tags

  depends_on = [
    module.cloudwatch,
    module.iam
  ]
}