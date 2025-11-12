# GitHub Workflows Setup Guide

This guide explains how to set up GitHub Actions workflows for automated infrastructure deployment.

## 🔧 Required GitHub Secrets

Before using the workflows, you need to configure the following secrets in your GitHub repository:

### AWS Credentials
1. Go to your GitHub repository → Settings → Secrets and variables → Actions
2. Add the following secrets:

```
AWS_ACCESS_KEY_ID        # Your AWS access key ID
AWS_SECRET_ACCESS_KEY    # Your AWS secret access key
```

### Infrastructure Configuration
```
KEY_PAIR_NAME           # Name of your AWS EC2 key pair (e.g., "viral-clip-generation-dev-key")
ALLOWED_SSH_CIDR        # IP range allowed for SSH (e.g., "203.0.113.0/24" or your company IP)
```

## 🌍 Environment Setup

### GitHub Environments

Create the following environments in your GitHub repository (Settings → Environments):

1. **dev** - Development environment
2. **staging** - Staging environment  
3. **prod** - Production environment

For each environment, you can configure:
- **Protection rules** (e.g., require reviews for production)
- **Environment secrets** (environment-specific configurations)
- **Deployment branches** (limit which branches can deploy)

## 🚀 Workflow Triggers

### Automatic Deployment
- **Push to `main` branch** → Deploys to **production**
- **Push to `develop` branch** → Deploys to **development**

### Manual Deployment
- **Workflow Dispatch** → Choose environment and action (plan/apply/destroy)

### Pull Request Validation
- **PR to `main`** → Runs terraform plan and comments results

## 📋 Workflow Steps

1. **Setup Phase**
   - Determines target environment based on branch/input
   - Configures deployment permissions

2. **Terraform Phase**
   - Configures AWS credentials
   - Installs Terraform
   - Creates environment-specific `terraform.tfvars`
   - Runs `terraform init`, `validate`, and `plan`
   - Applies changes if conditions are met

3. **Security Phase**
   - Runs Checkov security scanning
   - Uploads results to GitHub Security tab

## 🔒 Security Features

### Protection Rules (Recommended)
For production environment:
- Require review from administrators
- Restrict to `main` branch only
- Add deployment delay for extra safety

### Branch Protection
Set up branch protection rules:
- Require status checks to pass
- Require up-to-date branches
- Restrict pushes to `main`

## 📝 Usage Examples

### Deploy to Development
```bash
git checkout develop
git add .
git commit -m "Update infrastructure"
git push origin develop
```

### Deploy to Production
```bash
git checkout main
git merge develop
git push origin main
```

### Manual Deployment
1. Go to Actions tab in GitHub
2. Select "Deploy Infrastructure" workflow
3. Click "Run workflow"
4. Choose environment and action
5. Click "Run workflow"

### Plan Only (No Changes)
Use manual workflow with "plan" action to see what would change without applying.

## 🛠️ Customization

### Adding New Environments

1. **Create environment directory:**
   ```bash
   mkdir -p infra/environments/new-env
   cp -r infra/environments/dev/* infra/environments/new-env/
   ```

2. **Update workflow file:**
   Add your new environment to the choice options in `.github/workflows/deploy.yml`

3. **Create GitHub environment:**
   Add the new environment in GitHub repository settings

### Environment-Specific Secrets

You can override global secrets at the environment level:
1. Go to Settings → Environments → [Environment Name]
2. Add environment-specific secrets
3. These will override global secrets when deploying to that environment

## 🔍 Monitoring and Troubleshooting

### Viewing Deployment Status
- Check the Actions tab for workflow runs
- Each step shows detailed logs
- Failed deployments show error messages

### Common Issues

1. **AWS Permission Denied**
   - Check AWS credentials are correct
   - Verify IAM user has necessary permissions

2. **Key Pair Not Found**
   - Ensure key pair exists in target AWS region
   - Check KEY_PAIR_NAME secret is correct

3. **SSH Access Issues**
   - Verify ALLOWED_SSH_CIDR is set correctly
   - Check security group configurations

### Rollback Strategy
If deployment fails:
1. Check error logs in GitHub Actions
2. Fix issues in code
3. Re-run workflow
4. For emergency rollback, use manual workflow with "destroy" action

## 📊 Cost Optimization

### Development Environment
- Automatically destroys resources at end of day (optional)
- Uses smaller instance types
- Shorter log retention

### Staging Environment
- Can be scheduled to run only during business hours
- Medium-sized resources for testing

### Production Environment
- Always-on resources
- Larger instances for performance
- Extended log retention for compliance

## 🔄 Best Practices

1. **Always test in dev first**
2. **Use pull requests for infrastructure changes**
3. **Review terraform plans before applying**
4. **Monitor costs regularly**
5. **Keep secrets secure and rotated**
6. **Tag all resources consistently**
7. **Use least privilege AWS policies**

## 📱 Notifications

Set up notifications for workflow failures:
1. Go to repository Settings → Notifications
2. Configure email/Slack notifications for workflow failures
3. Consider using GitHub mobile app for real-time alerts