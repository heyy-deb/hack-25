output "ai_response_table_name" {
  description = "Name of the AI response table"
  value       = aws_dynamodb_table.ai_response_table.name
}

output "ai_response_table_arn" {
  description = "ARN of the AI response table"
  value       = aws_dynamodb_table.ai_response_table.arn
}

output "movie_meta_data_table_name" {
  description = "Name of the movie metadata table"
  value       = aws_dynamodb_table.movie_meta_data_table.name
}

output "movie_meta_data_table_arn" {
  description = "ARN of the movie metadata table"
  value       = aws_dynamodb_table.movie_meta_data_table.arn
}

output "clip_metadata_table_name" {
  description = "Name of the clip metadata table"
  value       = aws_dynamodb_table.clip_metadata_table.name
}

output "clip_metadata_table_arn" {
  description = "ARN of the clip metadata table"
  value       = aws_dynamodb_table.clip_metadata_table.arn
}

output "all_table_arns" {
  description = "List of all DynamoDB table ARNs"
  value = [
    aws_dynamodb_table.ai_response_table.arn,
    aws_dynamodb_table.movie_meta_data_table.arn,
    aws_dynamodb_table.clip_metadata_table.arn
  ]
}