# DynamoDB table: ai-response-table
resource "aws_dynamodb_table" "ai_response_table" {
  name           = var.ai_response_table_name
  billing_mode   = "PAY_PER_REQUEST"
  hash_key       = "id"

  attribute {
    name = "id"
    type = "S"
  }

  tags = var.tags
}

# DynamoDB table: movie-meta-data-table
resource "aws_dynamodb_table" "movie_meta_data_table" {
  name           = var.movie_meta_data_table_name
  billing_mode   = "PAY_PER_REQUEST"
  hash_key       = "movie_id"

  attribute {
    name = "movie_id"
    type = "S"
  }

  tags = var.tags
}

# DynamoDB table: clip-metadata-table with TTL
resource "aws_dynamodb_table" "clip_metadata_table" {
  name           = var.clip_metadata_table_name
  billing_mode   = "PAY_PER_REQUEST"
  hash_key       = "clip_id"

  attribute {
    name = "clip_id"
    type = "S"
  }

  ttl {
    attribute_name = "ttl"
    enabled        = true
  }

  tags = merge(var.tags, {
    TTLDays = var.clip_metadata_ttl_days
  })
}