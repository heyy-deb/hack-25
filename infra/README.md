# Viral Clip Generation Infrastructure

This directory contains Terraform configurations for deploying the AWS infrastructure required for the viral clip generation system. The infrastructure is organized using a modular approach, making it easier to manage, test, and deploy across different environments.

## Architecture Overview

The infrastructure includes:

- **S3 Bucket**: `viral-clip-generation` with folders for different stages of clip processing
- **DynamoDB Tables**: Three tables for storing AI responses, movie metadata, and clip metadata
- **SQS Queue**: `movie-processer-queue` for processing movie upload events
- **EC2 Instance**: `viral-clip-generation-service` for processing and generating clips
- **CloudWatch**: Logging and monitoring setup
- **IAM**: Roles and policies following least privilege principles
- **VPC**: Isolated network environment

## 🏗️ New Modular Structure

```
infra/
├── modules/                    # Reusable Terraform modules
│   ├── s3/                    # S3 bucket module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── dynamodb/              # DynamoDB tables module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── sqs/                   # SQS queue module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── iam/                   # IAM roles and policies module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── vpc/                   # VPC and networking module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── ec2/                   # EC2 instance module
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   ├── outputs.tf
│   │   └── user_data.sh
│   └── cloudwatch/            # CloudWatch logging module
│       ├── main.tf
│       ├── variables.tf
│       └── outputs.tf
├── environments/              # Environment-specific configurations
│   ├── dev/                   # Development environment
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   ├── outputs.tf
│   │   └── terraform.tfvars.example
│   ├── staging/               # Staging environment
│   │   ├── main.tf
│   │   ├── variables.tf
│   │   └── terraform.tfvars.example
│   └── prod/                  # Production environment
│       ├── main.tf
│       ├── variables.tf
│       └── terraform.tfvars.example
├── main_new.tf               # Root module (uses all sub-modules)
├── variables_new.tf          # Root variables
├── outputs_new.tf           # Root outputs
├── terraform.tfvars.example  # Example variables
└── README.md                 # This file
```

## 🚀 Quick Start

### Prerequisites

1. **AWS CLI** configured with appropriate credentials
2. **Terraform** >= 1.0 installed
3. **EC2 Key Pair** created in your target AWS region

### Option 1: Deploy Using Root Module (All Environments)

```bash
# Clone and navigate
cd infra

# Copy and edit variables
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your settings

# Initialize and deploy
terraform init
terraform plan
terraform apply
```

### Option 2: Deploy Specific Environment (Recommended for GitHub Workflows)

#### Development Environment
```bash
cd infra/environments/dev

# Copy and edit variables
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your dev settings

# Initialize and deploy
terraform init
terraform plan
terraform apply
```

#### Staging Environment
```bash
cd infra/environments/staging

# Copy and edit variables
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your staging settings

# Initialize and deploy
terraform init
terraform plan
terraform apply
```

#### Production Environment
```bash
cd infra/environments/prod

# Copy and edit variables
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your production settings

# Initialize and deploy
terraform init
terraform plan
terraform apply
```

## 🔧 Module Details

### S3 Module (`modules/s3/`)
- **Purpose**: Creates S3 bucket with folder structure, encryption, versioning, and lifecycle rules
- **Key Features**: 
  - Automatic folder structure creation
  - TTL configuration for initial-clips/
  - S3 event notifications to SQS
  - Bucket policies for manual uploads

### DynamoDB Module (`modules/dynamodb/`)
- **Purpose**: Creates three DynamoDB tables for the application
- **Tables**:
  - `ai-response-table`: Stores AI processing responses
  - `movie-meta-data-table`: Stores movie metadata
  - `clip-metadata-table`: Stores clip metadata with TTL
- **Features**: Pay-per-request billing, TTL configuration

### SQS Module (`modules/sqs/`)
- **Purpose**: Creates SQS queue for movie processing events
- **Features**:
  - Dead letter queue configuration
  - S3 event integration
  - EC2 access policies

### IAM Module (`modules/iam/`)
- **Purpose**: Creates IAM roles and policies with least privilege access
- **Components**:
  - EC2 instance role
  - S3, DynamoDB, SQS access policies
  - CloudWatch logging permissions
  - Instance profile

### VPC Module (`modules/vpc/`)
- **Purpose**: Creates isolated network environment
- **Components**:
  - VPC with DNS support
  - Public subnet
  - Internet gateway
  - Route tables

### EC2 Module (`modules/ec2/`)
- **Purpose**: Creates EC2 instance for application hosting
- **Features**:
  - Security groups with minimal required access
  - Encrypted EBS storage
  - CloudWatch agent installation
  - User data script for setup

### CloudWatch Module (`modules/cloudwatch/`)
- **Purpose**: Creates CloudWatch log groups for monitoring
- **Features**:
  - Configurable log retention
  - System and application log collection

## 🌍 Environment Configuration

### Development (`environments/dev/`)
- **Instance**: t3.micro (cost-effective)
- **Storage**: 30GB
- **TTL**: Shorter retention (3-7 days)
- **Logs**: 7-day retention
- **Network**: 10.10.x.x CIDR

### Staging (`environments/staging/`)
- **Instance**: t3.medium (balanced)
- **Storage**: 40GB
- **TTL**: Medium retention (5-14 days)
- **Logs**: 14-day retention
- **Network**: 10.20.x.x CIDR

### Production (`environments/prod/`)
- **Instance**: t3.large+ (configurable)
- **Storage**: 100GB
- **TTL**: Standard retention (7-30 days)
- **Logs**: 90-day retention
- **Network**: 10.0.x.x CIDR

## Security Considerations

1. **SSH Access**: Restrict `allowed_ssh_cidr` to your IP range
2. **Encryption**: S3 bucket uses SSE-S3, EBS volumes are encrypted
3. **VPC**: Instance runs in isolated VPC with controlled access
4. **IAM**: Least privilege access policies
5. **Security Groups**: Minimal required ports open

## Maintenance

### Updating TTL Settings

1. Modify variables in `terraform.tfvars`:
   ```hcl
   initial_clips_ttl_days = 14  # New value
   clip_metadata_ttl_days = 60  # New value
   ```

2. Apply changes:
   ```bash
   terraform apply
   ```

### Scaling EC2 Instance

1. Update `instance_type` variable
2. Apply changes (will cause instance replacement)

### Adding Additional IAM Permissions

1. Edit policies in `iam.tf`
2. Apply changes with `terraform apply`

## Troubleshooting

### Common Issues

1. **Key Pair Not Found**: Ensure the key pair exists in your target region
2. **Permission Denied**: Check AWS credentials and IAM permissions
3. **Instance Not Starting**: Check CloudWatch logs and user data script
4. **S3 Events Not Working**: Verify SQS queue policy and S3 notification configuration

### Useful Commands

```bash
# Check infrastructure status
terraform show

# View current state
terraform state list

# Check outputs
terraform output

# Destroy infrastructure (careful!)
terraform destroy
```

## Cost Optimization

- Use `t3.micro` or `t3.small` for development/testing
- Configure S3 lifecycle policies for cost-effective storage
- Monitor CloudWatch usage and adjust log retention
- Consider using Spot instances for non-critical workloads

## Support

For issues or questions:
1. Check CloudWatch logs for application errors
2. Verify IAM permissions and resource configurations
3. Review Terraform state for configuration drift
4. Check AWS service limits and quotas