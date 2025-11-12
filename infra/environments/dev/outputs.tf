# Development environment outputs
output "environment" {
  description = "Environment name"
  value       = "development"
}

output "ssh_connection" {
  description = "SSH connection command for development instance"
  value       = module.viral_clip_infrastructure.ssh_connection_command
}

output "s3_bucket_name" {
  description = "S3 bucket name for development"
  value       = module.viral_clip_infrastructure.s3_bucket_name
}

output "instance_ip" {
  description = "Public IP of development instance"
  value       = module.viral_clip_infrastructure.ec2_instance_public_ip
}