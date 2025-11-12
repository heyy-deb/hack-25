variable "ai_response_table_name" {
  description = "Name of the AI response table"
  type        = string
  default     = "ai-response-table"
}

variable "movie_meta_data_table_name" {
  description = "Name of the movie metadata table"
  type        = string
  default     = "movie-meta-data-table"
}

variable "clip_metadata_table_name" {
  description = "Name of the clip metadata table"
  type        = string
  default     = "clip-metadata-table"
}

variable "clip_metadata_ttl_days" {
  description = "TTL for clip metadata table in days"
  type        = number
  default     = 30
}

variable "tags" {
  description = "Tags to apply to DynamoDB resources"
  type        = map(string)
  default     = {}
}