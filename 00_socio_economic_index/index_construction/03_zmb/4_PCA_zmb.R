
rm(list = ls())

# =========================================================
# 1. Load packages
# =========================================================

pkgs <- c("tidyverse", "psych", "fastDummies", "viridis", "unhcrthemes"
          )

invisible(lapply(pkgs, function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
  }
  library(pkg, character.only = TRUE)
}))

# =========================================================
# 2. Read data
# =========================================================

main <- read.csv("survey_data/main_zmb_wealth_aligned_2025.csv", stringsAsFactors = FALSE)

# =========================================================
# 3. Helper functions
# =========================================================

# Check whether a column exists in a data frame
hascol <- function(df, nm) {
  nm %in% names(df)
}

# Convert common yes/no style variables to binary 1/0
to_bin <- function(x) {
  if (is.logical(x)) return(as.integer(x))
  
  if (is.factor(x)) x <- as.character(x)
  
  if (is.character(x)) {
    xl <- trimws(tolower(x))
    
    valid_vals <- c("yes", "no", "y", "n", "1", "0", "true", "false", "", NA)
    if (all(xl %in% valid_vals)) {
      return(as.integer(xl %in% c("yes", "y", "1", "true")))
    }
  }
  
  return(x)
}

# # Min-max rescale to 0-100
# rescale_0_100 <- function(x) {
#   rng <- range(x, na.rm = TRUE)
#   if (diff(rng) == 0) return(rep(0, length(x)))
#   ((x - rng[1]) / (rng[2] - rng[1])) * 100
# }

# =========================================================
# 4. Select variables for socioeconomic-index workflow
#    Meta variables are kept for later attachment, not PCA
# =========================================================

main_WI <- main %>%
  select(
    # Metadata / grouping variables (not used in PCA)
    any_of(c('ID',"start", "end","pop_groups", "urban_bin", "Region", "lat", "lon")),
    
    # WASH / energy / related indicators
    any_of(c(
      "Improved_dw", "Improved_dw_final", "electricity",
      "shared_san_facility", "Improved_san",
      "Clean_cookingfuel", "HH_30a"
    )),
    
    # Housing materials
    any_of(c(
      "HH02_finished", "HH03_finished", "HH06_finished",
      "HH02_rudimentary", "HH03_rudimentary", "HH06_rudimentary",
      "HH02_natural", "HH03_natural", "HH06_natural"
    )),
    
    # Socio-economic and dwelling structure items
    any_of(c("crowding_cat", "persons_per_room", "agricultural_land_ha")),
    
    # Asset variables
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04")
  )

# =========================================================
# 5. Recode agricultural land into categories and dummies
#    We exclude the raw continuous land variable afterwards
# =========================================================

if (hascol(main_WI, "agricultural_land_ha")) {
  main_WI <- main_WI %>%
    mutate(
      land_bin = case_when(
        is.na(agricultural_land_ha) ~ NA_character_,
        agricultural_land_ha == 0   ~ "0",
        agricultural_land_ha <= 5   ~ "1_5",
        agricultural_land_ha > 5    ~ "5_plus"
      )
    ) %>%
    fastDummies::dummy_cols(
      "land_bin",
      remove_first_dummy = TRUE,
      remove_selected_columns = FALSE,
      ignore_na = TRUE
    ) %>%
    select(-agricultural_land_ha)
}

# =========================================================
# 6. Build PCA input matrix
#    Drop metadata columns first
# =========================================================

pca_df <- main_WI %>%
  select(-any_of(c('ID',"start", "end","pop_groups", "urban_bin", "Region", "lat", "lon")))

# Convert yes/no type items to binary where possible
pca_df <- pca_df %>%
  mutate(across(everything(), to_bin))

# Remove original categorical land variable if still present
pca_df <- pca_df %>%
  select(-any_of("land_bin"))

# Replace NA with 0
# This follows a simple DHS-style practical treatment when asset ownership
# indicators are missing, though in some analyses multiple imputation may be preferred.
pca_df <- pca_df %>%
  mutate(across(everything(), ~ replace(., is.na(.), 0)))

# =========================================================
# 7. Remove near-constant or zero-variance variables
# =========================================================

zero_var <- sapply(pca_df, function(v) {
  if (!is.numeric(v)) return(TRUE)
  var(v, na.rm = TRUE) == 0
})

pca_df <- pca_df %>%
  select(where(~ TRUE)) %>%
  select(!all_of(names(zero_var)[zero_var]))

# =========================================================
# 8. Remove extremely rare or extremely common binary variables
#    This helps stabilize PC1
# =========================================================

is_binary <- sapply(pca_df, function(v) is.numeric(v) && all(v %in% c(0, 1)))

if (any(is_binary)) {
  prev <- sapply(pca_df[, is_binary, drop = FALSE], mean, na.rm = TRUE)
  keep_binary <- names(prev)[prev >= 0.01 & prev <= 0.99]
  
  pca_df <- bind_cols(
    pca_df[, !is_binary, drop = FALSE],
    pca_df[, keep_binary, drop = FALSE]
  )
}

# =========================================================
# 9. Create auxiliary simple scores
#    These are for reporting/diagnostics and can be included in the 
#    in the PCA input if they help reduce clumping.
# =========================================================

living_vars <- intersect(
  c("Improved_dw", "Improved_dw_final", "electricity", "Clean_cookingfuel", "Improved_san"),
  names(pca_df)
)

asset_vars <- names(pca_df)[stringr::str_detect(names(pca_df), "^Assets")]

living_conditions_score <- if (length(living_vars) > 0) {
  rowSums(pca_df[, living_vars, drop = FALSE], na.rm = TRUE)
} else {
  rep(NA_real_, nrow(pca_df))
}

asset_score <- if (length(asset_vars) > 0) {
  rowSums(pca_df[, asset_vars, drop = FALSE], na.rm = TRUE)
} else {
  rep(NA_real_, nrow(pca_df))
}

# =========================================================
# 10. PCA
#     DHS/IWI-style wealth indexing usually uses:
#     - first principal component
#     - no rotation
#     - correlation-based structure
# =========================================================

pca_df$living_conditions_score = living_conditions_score
pca_df$asset_score = asset_score

main_pca <- psych::principal(
  r      = pca_df,
  nfactors = 1,
  rotate   = "none",
  covar    = FALSE,
  cor      = "mixed",
  scores   = TRUE
)

# =========================================================
# 11. Extract PCA outputs and diagnostics
# =========================================================

pc1_scores <- as.numeric(main_pca$scores[, 1])
prop_var   <- as.numeric(main_pca$Vaccounted["Proportion Var", 1])
eig1       <- as.numeric(main_pca$values[1])

cat(sprintf("PC1 proportion variance explained: %.2f%%\n", 100 * prop_var))
cat(sprintf("First eigenvalue: %.4f\n", eig1))

ties <- sum(duplicated(round(pc1_scores, 4)))
cat("Tied PC1 scores (rounded to 4 d.p.):", ties, "\n")

# Inspect strongest drivers of socioeconomic score
loadings_df <- data.frame(
  variable = rownames(main_pca$loadings),
  loading  = as.numeric(main_pca$loadings[, 1])
) %>%
  arrange(desc(abs(loading)))

# print(head(loadings_df, 15))

# =========================================================
# 12. Attach results back to main data
# =========================================================


socioeconomic_index_zmb <- main_WI %>%
  mutate(
    socioeconomic_score = pc1_scores,
    living_conditions_score = living_conditions_score,
    asset_score = asset_score,
    Group = "FDS Zambia",
    pop_groups = case_when(
      pop_groups == "host community member" ~ "Host community members",
      pop_groups == "refugee" ~ "Refugees",
      TRUE ~ pop_groups
    ),
    min_score = min(pc1_scores),
    max_score = max(pc1_scores),
    scale_value_denom = max_score + abs(min_score),
    socioeconomic_index_0_100 = ((socioeconomic_score + abs(min_score))/ scale_value_denom)*100,
  ) |> 
  select(-c(min_score,max_score,scale_value_denom)) 

print(names(socioeconomic_index_zmb))

# =========================================================
# 13. Plot distribution of rescaled socioeconomic index
# =========================================================

# Violin plot

ggplot(socioeconomic_index_zmb, aes(x = "", y = socioeconomic_index_0_100, fill = Group)) +
  geom_violin(alpha = 0.5, color = NA) +
  geom_boxplot(
    outlier.size = 1,
    color = "black",
    linewidth = 0.8,
    alpha = 0.7,
    show.legend = FALSE,
    width = 0.15
  ) +
  scale_fill_manual(values = c("FDS Zambia" = "#1184b1ff")) +
  facet_wrap(~ Group) +
  labs(
    x = "Survey",
    y = "Rescaled socioeconomic index (0-100)"
  ) +
  theme_minimal() +
  unhcrthemes::theme_unhcr() +
  theme(legend.position = "none")

# density plot

mean_val <- mean(socioeconomic_index_zmb$socioeconomic_index_0_100, na.rm = TRUE)

ggplot(socioeconomic_index_zmb, aes(x = socioeconomic_index_0_100, fill = Group, color = Group)) +
  geom_density(alpha = 0.35, linewidth = 1) +
  geom_vline(xintercept = mean_val, linetype = "dashed", linewidth = 1) +
  annotate(
    "text",
    x = mean_val,
    y = Inf,
    label = paste0("Mean = ", round(mean_val, 2)),
    vjust = 1.5,
    hjust = -0.05,
    size = 4
  ) +
  scale_fill_manual(values = c("FDS Zambia" = "#1184b1ff")) +
  scale_color_manual(values = c("FDS Zambia" = "#1184b1ff")) +
  facet_wrap(~ Group) +
  labs(
    x = "Rescaled socioeconomic index (0-100)",
    y = "Density"
  ) +
  theme_minimal() +
  unhcrthemes::theme_unhcr() +
  theme(legend.position = "none")

# =========================================================
# 14. Export output
# =========================================================

# write.csv(
#   socioeconomic_index_zmb,
#   "aligned_data_wealth_index/main_WI_fds_assets_with_socioeconomic_index_zmb_01142026.csv",
#   row.names = FALSE
# )

