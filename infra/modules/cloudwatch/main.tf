# CloudWatch Log Group
resource "aws_cloudwatch_log_group" "ec2_log_group" {
  name              = var.log_group_name
  retention_in_days = var.log_retention_days

  tags = var.tags
}