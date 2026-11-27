

rm(list = ls())

pkgs <- c(
  "haven", "forcats", "sf", "readxl", "writexl", "viridis", "purrr", "stringr",
  "stringi", "foreign", "modelsummary", "stargazer", "broom", "labelled",
  "psych", "factoextra", "mice", "fastDummies", "gridExtra", "unhcrthemes",
  "GPArotation", "Hmisc", "gt", "webshot2",  "tidyverse",
  "kableExtra",  "corrplot",  "naniar",  "VIM",  "car",  "rstatix",  "ggpubr",
  "broom",  "effectsize",  "scales",  "patchwork",  "gt",  "gtsummary",  "modelsummary", 'lubridate'
)


# Install missing packages and load all packages
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))

main <- read.csv( "survey_data/main_ssd.csv")



main <- main %>%
  mutate(
    urban_bin = case_when(
      Intro_09 == 3 ~ 1, 
      TRUE ~ 0))

#table(main$urban_bin)


#select all variables for final dataset
main_WI <- main %>%
  select(
    # Core service access variables
    ID,
    wgh_samp_resc_str,
    Intro_07_1,
    Region,
    group,
    urban_bin,
    Improved_dw,             # Improved drinking water
    Improved_dw_final,      # Improved drinking water, <30 min
    electricity,            # Has electricity
    shared_san_facility,     # Shared toilet facility?
    Improved_san,            # Type of toilet facility
    crowding_cat,            # Overcrowding index
    Clean_cookingfuel,       # Clean cooking fuel
    Land01,
    agricultural_land_ha,
    House01,
    HH_30a,
    
    # Housing materials
    HH02_finished,
    HH03_finished,
    HH06_finished,
    HH02_rudimentary,
    HH03_rudimentary,
    HH06_rudimentary,
    HH02_natural,
    HH03_natural,
    HH06_natural,
    
    #Assets
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04")
  )


main_WI_urban <- main %>%
  filter(urban_bin == 1) %>%
  select(
    # Core service access variables
    ID,
    wgh_samp_resc_str,
    Intro_07_1,
    Region,
    group,
    urban_bin,
    Improved_dw,             # Improved drinking water
    Improved_dw_final,      # Improved drinking water, <30 min
    electricity,            # Has electricity
    shared_san_facility,     # Shared toilet facility?
    Improved_san,            # Type of toilet facility
    crowding_cat,            # Overcrowding index
    Clean_cookingfuel,       # Clean cooking fuel
    Land01,
    agricultural_land_ha,
    House01,
    HH_30a,
    
    # Housing materials
    HH02_finished,
    HH03_finished,
    HH06_finished,
    HH02_rudimentary,
    HH03_rudimentary,
    HH06_rudimentary,
    HH02_natural,
    HH03_natural,
    HH06_natural,
    
    #Assets
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04")
  )


main_WI_rural <- main %>%
  filter(urban_bin == 0) %>%
  select(
    # Core service access variables
    ID,
    wgh_samp_resc_str,
    Intro_07_1,
    Region,
    group,
    urban_bin,
    Improved_dw,             # Improved drinking water
    Improved_dw_final,      # Improved drinking water, <30 min
    electricity,            # Has electricity
    shared_san_facility,     # Shared toilet facility?
    Improved_san,            # Type of toilet facility
    crowding_cat,            # Overcrowding index
    Clean_cookingfuel,       # Clean cooking fuel
    Land01,
    agricultural_land_ha,
    House01,
    HH_30a,
    
    # Housing materials
    HH02_finished,
    HH03_finished,
    HH06_finished,
    HH02_rudimentary,
    HH03_rudimentary,
    HH06_rudimentary,
    HH02_natural,
    HH03_natural,
    HH06_natural,
    
    #Assets
    starts_with("Assets01"),
    starts_with("Assets02"),
    starts_with("Assets04")
  )




# print(main_WI)
# str(main_WI)


#remove variables with zero variation
zero_sd_vars_main <- sapply(main_WI[ , 7:ncol(main_WI)], function(x) sd(x, na.rm = TRUE) == 0)
removed_vars_main <- names(main_WI)[which(zero_sd_vars_main) + 6]  # +5 to account for starting at column 5
main_WI <- main_WI[ , !(names(main_WI) %in% removed_vars_main)]
cat("Removed variables from main:", removed_vars_main, "\n")


zero_sd_vars_urban <- sapply(main_WI_urban[ , 7:ncol(main_WI_urban)], function(x) sd(x, na.rm = TRUE) == 0)
removed_vars_urban <- names(main_WI_urban)[which(zero_sd_vars_urban) + 6]  # +6 to account for starting at column 5
main_WI_urban <- main_WI_urban[ , !(names(main_WI_urban) %in% removed_vars_urban)]
cat("Removed variables from urban:", removed_vars_urban, "\n")


zero_sd_vars_rural <- sapply(main_WI_rural[ , 7:ncol(main_WI_rural)], function(x) sd(x, na.rm = TRUE) == 0)
removed_vars_rural <- names(main_WI_rural)[which(zero_sd_vars_rural) + 6]  # +6 to account for starting at column 5
main_WI_rural <- main_WI_rural[ , !(names(main_WI_rural) %in% removed_vars_rural)]
cat("Removed variables from rural:", removed_vars_rural, "\n")



#PCA
#calc combined PCA
main_pca <- psych::principal(
  main_WI[, 7:ncol(main_WI)],        # select only binary variables
  rotate = "varimax",           # optional rotation
  nfactors = 1,                 # number of components
  covar = TRUE,                 # use covariance matrix (not correlation)
  cor = "mixed",
  scores = TRUE                 # return scores
)



# Run PCA for urban dataset
main_pca_urban <- psych::principal(
  main_WI_urban[, 7:ncol(main_WI_urban)],        # select only binary variables
  rotate = "varimax",           # optional rotation
  nfactors = 1,                 # number of components
  covar = TRUE,
  cor = "mixed",
  scores = TRUE                 # return scores
)

# Run PCA for rural dataset
main_pca_rural <- psych::principal(
  main_WI_rural[, 7:ncol(main_WI_rural)],        # select only binary variables
  rotate = "varimax",           # optional rotation
  nfactors = 1,                 # number of components
  covar = TRUE,                 # use covariance matrix (not correlation)
  cor = "mixed",
  scores = TRUE                 # return scores
)

#Merge pca scores into main dataset
main_WI$comscore <- main_pca$scores[,1]
main_WI$lon = main$X_Final_04_longitude
main_WI$lat = main$X_Final_04_latitude

# write.csv(main_WI,'aligned_data_wealth_index/main_WI_fds_assets_with_wealth_index_01142026.csv',row.names = F)

main_WI$urbscore <- NA
main_WI$rurscore <- NA
main_WI$urbscore[main_WI$urban_bin == 1] <- main_pca_urban$scores[, 1]
main_WI$rurscore[main_WI$urban_bin == 0] <- main_pca_rural$scores[, 1]


#Run Separate regressions to link urban/rural PCA scores to common pca score
# Urban regression: comscore ~ urbscore
urban_model <- lm(comscore ~ urbscore, data = main_WI, subset = urban_bin == 1)

# Rural regression: comscore ~ rurscore
rural_model <- lm(comscore ~ rurscore, data = main_WI, subset = urban_bin == 0)

# Extract coefficients
urb_const <- coef(urban_model)[1]
urb_coeff <- coef(urban_model)[2]

rur_const <- coef(rural_model)[1]
rur_coeff <- coef(rural_model)[2]


#Construct Combined Wealth index (combscore)
main_WI$combscore <- NA
main_WI$combscore[main_WI$urban_bin == 1] <- urb_const + urb_coeff * main_WI$urbscore[main_WI$urban_bin == 1]
main_WI$combscore[main_WI$urban_bin == 0] <- rur_const + rur_coeff * main_WI$rurscore[main_WI$urban_bin == 0]



#Combined/national quintiles
main_WI <- main_WI %>%
  filter(!is.na(combscore)) %>%
  mutate(
    q_combscore = ntile(combscore, 5),
    q_combscore = factor(q_combscore, levels = 1:5,
                         labels = c("Poorest", "Second", "Middle", "Fourth", "Richest"))
  )

#Common/Join PCA Quintiles
main_WI <- main_WI %>%
  filter(!is.na(comscore)) %>%
  mutate(
    wealth_quintile = ntile(comscore, 5),
    wealth_quintile = factor(wealth_quintile, levels = 1:5, 
                             labels = c("Poorest", "Second", "Middle", "Fourth", "Richest"))
  )


main_WI<- main_WI[!is.na(main_WI$combscore), ]
main_pca_SSD <- main_pca





# #using joint calculation & comparing refugees in north and south and host community
# main_WI %>%
#   filter(group %in% c("Refugees South", "Refugees North", "Host Community North"),
#          !is.na(wealth_quintile)) %>%
#   mutate(wealth_quintile = fct_rev(wealth_quintile)) %>%  # Reverse order
#   ggplot(aes(x = group, fill = wealth_quintile)) +
#   geom_bar(position = "fill") +
#   xlab("Group") +
#   ylab("Percentage") +
#   ggtitle("Wealth Distribution FDS South Sudan") +
#   scale_y_continuous(labels = scales::percent_format()) +
#   scale_fill_unhcr_d(guide = guide_legend(reverse = TRUE)) +  # Reverse legend
#   theme_unhcr() +
#   theme(axis.title.x = element_blank(),
#         axis.title.y = element_blank())+
#   coord_flip()


# ggsave("survey_data/figures/quintiles_SSD.png", width = 6, height = 4, dpi = 300)



# #More Graphs: 
# #RUNNING URBAN/RURAL SEPARATELY
# main_WI %>%
#   filter(group %in% c("Refugees South", "Refugees North", "Host Community North"),
#          !is.na(q_combscore)) %>%
#   mutate(q_combscore = fct_rev(q_combscore)) %>%  # Reverse order
#   ggplot(aes(x = group, fill = q_combscore)) +
#   geom_bar(position = "fill") +
#   xlab("Group") +
#   ylab("Percentage") +
#   ggtitle("Wealth Distribution by Group") +
#   scale_y_continuous(labels = scales::percent_format()) +
#   scale_fill_unhcr_d(guide = guide_legend(reverse = TRUE)) +  # Use UNHCR color palette
#   theme_unhcr() +
#   coord_flip()


# main_WI %>%
#   filter(Intro_07_1 %in% c(1, 3), !is.na(q_combscore)) %>%
#   mutate(
#     population_group = case_when(
#       Intro_07_1 == 1 ~ "Refugees",
#       Intro_07_1 == 3 ~ "Host Community"
#     )
#   ) %>%
#   mutate(q_combscore = fct_rev(q_combscore)) %>%  # Reverse order
#   ggplot(aes(x = population_group, fill = q_combscore)) +
#   geom_bar(position = "fill") +
#   xlab("Population Group") +
#   ylab("Percentage") +
#   ggtitle("Wealth Distribution: Refugees vs. Host Community") +
#   scale_y_continuous(labels = scales::percent_format()) +
#   scale_fill_unhcr_d(guide = guide_legend(reverse = TRUE)) +  # Use UNHCR color palette
#   theme_unhcr() +
#   coord_flip()



#################################################################
#################################################################
#################################################################



df <- read.csv( "survey_data/main_ssd.csv")


# Calculate asset_score
living_conditions_index = df[,c('Improved_dw' , 'Improved_dw_final', 'electricity' , 'Clean_cookingfuel', 'Improved_san','crowding_cat')]
df$living_conditions_score <- rowSums(living_conditions_index, na.rm = TRUE)
df$living_conditions_category = ifelse(df$living_conditions_score>=2,'Good living conditions','Poor living conditions')

asset_score = df |> select(starts_with("Assets"))
df$asset_score = rowSums(asset_score, na.rm = TRUE)
df$asset_category = ifelse(df$asset_score>=5,'Good living conditions','Poor living conditions')

# # Convert interview date to proper date format and create monthly aggregation
# df <- df %>%
#   mutate(interviewdate = as.Date(start),
#          year_month = floor_date(interviewdate, "month"))

# # Sum living conditions scores by month
# monthly_data <- df %>%
#   group_by(year_month) %>%
#   summarise(
#     total_score = mean(living_conditions_score, na.rm = TRUE),
#     interview_count = n(),
#     .groups = 'drop'
#   )

# # UNHCR color palette
# unhcr_blue <- "#0072BC"
# unhcr_light_blue <- "#338EC9"
# unhcr_grey <- "#666666"

# # Create the plot
# plot <- monthly_data %>%
#   ggplot(aes(x = year_month, y = total_score)) +
  
#   # Add columns/bars
#   geom_col(fill = unhcr_blue, alpha = 0.8, width = 25) +
  
#   # Add connecting line
#   geom_line(color = unhcr_light_blue, size = 1.2) +
  
#   # Add points on top of bars
#   geom_point(color = unhcr_blue, size = 3) +
  
#   # Customize scales
#   scale_x_date(date_labels = "%b %Y", 
#                date_breaks = "1 month",
#                expand = expansion(mult = c(0.02, 0.02))) +
#   scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  
#   # Add labels
#   labs(title = "Monthly Total Living Conditions Scores",
#        subtitle = paste("Aggregated from", nrow(df), "interviews across", nrow(monthly_data), "months in 2023"),
#        x = "Month",
#        y = "Total Living Conditions Score",
#        caption = "Data visualization with UNHCR theme") +
  
#   # Apply UNHCR-inspired theme
#   theme_minimal() +
#   theme(
#     # Plot background
#     plot.background = element_rect(fill = "white", color = NA),
#     panel.background = element_rect(fill = "white", color = NA),
    
#     # Grid lines
#     panel.grid.major = element_line(color = "#E8E8E8", size = 0.5),
#     panel.grid.minor = element_line(color = "#F5F5F5", size = 0.25),
    
#     # Text elements
#     plot.title = element_text(color = unhcr_blue, size = 16, face = "bold",
#                              margin = margin(b = 5)),
#     plot.subtitle = element_text(color = unhcr_grey, size = 12,
#                                 margin = margin(b = 15)),
#     axis.title = element_text(color = unhcr_grey, size = 11, face = "bold"),
#     axis.text = element_text(color = unhcr_grey, size = 10),
#     plot.caption = element_text(color = unhcr_grey, size = 9, 
#                                hjust = 0, margin = margin(t = 15)),
    
#     # Axis lines
#     axis.line = element_line(color = unhcr_grey, size = 0.5),
    
#     # Margins
#     plot.margin = margin(20, 20, 20, 20),
    
#     # Rotate x-axis labels for better readability
#     axis.text.x = element_text(angle = 45, hjust = 1)
#   )

# # Display the plot
# print(plot)

# # Optional: Save the plot
# # ggsave("living_conditions_unhcr.png", plot, 
# #        width = 12, height = 8, dpi = 300, bg = "white")

# # Display summary statistics
# cat("\n=== Data Summary ===\n")
# cat("Date range:", as.character(min(df$interviewdate)), "to", as.character(max(df$interviewdate)), "\n")
# cat("Total interviews:", nrow(df), "\n")
# cat("Number of months:", nrow(monthly_data), "\n")
# cat("\nMonthly totals:\n")
# print(monthly_data)
# cat("\nOverall statistics:\n")
# cat("Total score across all months:", sum(monthly_data$total_score), "\n")
# cat("Average monthly total:", round(mean(monthly_data$total_score), 1), "\n")
# cat("Highest monthly total:", max(monthly_data$total_score), "\n")
# cat("Lowest monthly total:", min(monthly_data$total_score), "\n")



# df <- df %>%
#   mutate(interviewdate = as.Date(start),
#          year_month = floor_date(interviewdate, "month"))

# # Sum living conditions scores by month
# monthly_data <- df %>%
#   group_by(year_month) %>%
#   summarise(
#     total_score = mean(asset_score, na.rm = TRUE),
#     interview_count = n(),
#     .groups = 'drop'
#   ) |> 
#   filter(lubridate::month(year_month) %in% 4:11) # exlude dec - few obs

# # UNHCR color palette
# unhcr_blue <- "#0072BC"
# unhcr_light_blue <- "#338EC9"
# unhcr_grey <- "#666666"

# # Create the plot
# plot <- monthly_data %>%
#   ggplot(aes(x = year_month, y = total_score)) +
  
#   # Add columns/bars
#   geom_col(fill = unhcr_blue, alpha = 0.8, width = 25) +
  
#   # Add connecting line
#   geom_line(color = unhcr_light_blue, size = 1.2) +
  
#   # Add points on top of bars
#   geom_point(color = unhcr_blue, size = 3) +
  
#   # Customize scales
#   scale_x_date(date_labels = "%b %Y", 
#                date_breaks = "1 month",
#                expand = expansion(mult = c(0.02, 0.02))) +
#   scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  
#   # Add labels
#   labs(title = "Monthly Total Asset Scores",
#        subtitle = paste("Aggregated from", nrow(df), "interviews across", nrow(monthly_data), "months in 2023"),
#        x = "Month",
#        y = "Total Asset Score",
#        caption = "Data visualization with UNHCR theme") +
  
#   # Apply UNHCR-inspired theme
#   theme_minimal() +
#   theme(
#     # Plot background
#     plot.background = element_rect(fill = "white", color = NA),
#     panel.background = element_rect(fill = "white", color = NA),
    
#     # Grid lines
#     panel.grid.major = element_line(color = "#E8E8E8", size = 0.5),
#     panel.grid.minor = element_line(color = "#F5F5F5", size = 0.25),
    
#     # Text elements
#     plot.title = element_text(color = unhcr_blue, size = 16, face = "bold",
#                              margin = margin(b = 5)),
#     plot.subtitle = element_text(color = unhcr_grey, size = 12,
#                                 margin = margin(b = 15)),
#     axis.title = element_text(color = unhcr_grey, size = 11, face = "bold"),
#     axis.text = element_text(color = unhcr_grey, size = 10),
#     plot.caption = element_text(color = unhcr_grey, size = 9, 
#                                hjust = 0, margin = margin(t = 15)),
    
#     # Axis lines
#     axis.line = element_line(color = unhcr_grey, size = 0.5),
    
#     # Margins
#     plot.margin = margin(20, 20, 20, 20),
    
#     # Rotate x-axis labels for better readability
#     axis.text.x = element_text(angle = 45, hjust = 1)
#   )

# # Display the plot
# print(plot)

# # Optional: Save the plot
# # ggsave("living_conditions_unhcr.png", plot, 
# #        width = 12, height = 8, dpi = 300, bg = "white")

# # Display summary statistics
# cat("\n=== Data Summary ===\n")
# cat("Date range:", as.character(min(df$interviewdate)), "to", as.character(max(df$interviewdate)), "\n")
# cat("Total interviews:", nrow(df), "\n")
# cat("Number of months:", nrow(monthly_data), "\n")
# cat("\nMonthly totals:\n")
# print(monthly_data)
# cat("\nOverall statistics:\n")
# cat("Total score across all months:", sum(monthly_data$total_score), "\n")
# cat("Average monthly total:", round(mean(monthly_data$total_score), 1), "\n")
# cat("Highest monthly total:", max(monthly_data$total_score), "\n")
# cat("Lowest monthly total:", min(monthly_data$total_score), "\n")



df <- read.csv( "survey_data/main_ssd.csv")


# Calculate asset_score
living_conditions_index = df[,c('Improved_dw' , 'Improved_dw_final', 'electricity' , 'Clean_cookingfuel', 'Improved_san','crowding_cat')]
df$living_conditions_score <- rowSums(living_conditions_index, na.rm = TRUE)
df$living_conditions_category = ifelse(df$living_conditions_score>=2,'Good living conditions','Poor living conditions')

asset_score = df |> select(starts_with("Assets"))
df$asset_score = rowSums(asset_score, na.rm = TRUE)
df$asset_category = ifelse(df$asset_score>=5,'Good living conditions','Poor living conditions')



df <- df %>% #filter(Region != 'North') |> 
  mutate(interviewdate = as.Date(start),
         year_month = floor_date(interviewdate, "month")) %>%
  mutate(period_num = ifelse(month(interviewdate) <=8,1,2 ),
period_label = ifelse(month(period_num) ==1,'Q1','Q2' ),
    # Create 2-month periods
    # period_num = case_when(
    #   month(interviewdate) %in% c(4, 7) ~ 1,    # Apr-May
    #   month(interviewdate) %in% c(8, 11) ~ 2,    # Jun-Jul
    #   #month(interviewdate) %in% c(10, 12) ~ 3,    # Aug-Sep
    #   # month(interviewdate) %in% c(10, 11) ~ 4,  # Oct-Nov
    #   # month(interviewdate) %in% c(12, 1) ~ 5,   # Dec-Jan
    #   # month(interviewdate) %in% c(2, 3) ~ 6,    # Feb-Mar
    #   TRUE ~ NA_real_
    # ),
    # period_label = case_when(
    #   period_num == 1 ~ "Q1",
    #   period_num == 2 ~ "Q2", 
    #   # period_num == 3 ~ "Oct-Dec",
    #   # period_num == 4 ~ "Oct-Nov",
    #   # period_num == 5 ~ "Dec 2023-Jan 2024",
    #   # period_num == 6 ~ "Feb-Mar 2024",
    #   TRUE ~ "Unknown"
    # )
  ) |> filter(!is.na(period_label))

# Sum living conditions scores by 2-month periods
period_data <- df %>%
  group_by(period_num, period_label) %>%
  summarise(
    total_score = sum(living_conditions_score, na.rm = TRUE),
    observation_count = n(),
    avg_score = round(mean(living_conditions_score, na.rm = TRUE), 2),
    .groups = 'drop'
  ) %>%
  arrange(period_num) 

# UNHCR color palette
unhcr_blue <- "#0072BC"
unhcr_light_blue <- "#338EC9"
unhcr_grey <- "#666666"

# Create the plot
plot <- period_data %>%
  ggplot(aes(x = reorder(period_label, period_num), y = avg_score)) +
  
  # Add columns/bars
  geom_col(fill = unhcr_blue, alpha = 0.8, width = 0.7) +
  
  # Add connecting line
  geom_line(aes(group = 1), color = unhcr_light_blue, size = 1.2) +
  
  # Add points on top of bars
  geom_point(color = unhcr_blue, size = 3) +
  
  # Add text labels for observation counts on top of bars
  geom_text(aes(label = paste("n =", observation_count)), 
            vjust = -0.5, color = unhcr_grey, size = 3.5, fontface = "bold") +
  
  # # Add text labels for total scores inside bars
  # geom_text(aes(label = total_score), 
  #           vjust = 1.5, color = "white", size = 4, fontface = "bold") +
  
  # Customize scales
  scale_y_continuous(expand = expansion(mult = c(0, 0.1))) +
  
  # Add labels
  labs(title = "Living Conditions Scores by 2-Month Periods",
      #  subtitle = paste("Aggregated from", nrow(df), "interviews across", nrow(period_data), "periods in 2023"),
       x = "Time Period",
       y = "Total Living Conditions Score"
       ) +
  
  # Apply UNHCR-inspired theme
  theme_minimal() +
  theme(
    # Plot background
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    
    # Grid lines
    panel.grid.major = element_line(color = "#E8E8E8", size = 0.5),
    panel.grid.minor = element_line(color = "#F5F5F5", size = 0.25),
    
    # Text elements
    plot.title = element_text(color = unhcr_blue, size = 16, face = "bold",
                             margin = margin(b = 5)),
    plot.subtitle = element_text(color = unhcr_grey, size = 12,
                                margin = margin(b = 15)),
    axis.title = element_text(color = unhcr_grey, size = 11, face = "bold"),
    axis.text = element_text(color = unhcr_grey, size = 10),
    plot.caption = element_text(color = unhcr_grey, size = 9, 
                               hjust = 0, margin = margin(t = 15)),
    
    # Axis lines
    axis.line = element_line(color = unhcr_grey, size = 0.5),
    
    # Margins
    plot.margin = margin(20, 20, 20, 20),
    
    # X-axis labels (no rotation needed for fewer periods)
    axis.text.x = element_text(hjust = 0.5)
  )

# Display the plot
print(plot)

# Optional: Save the plot
# ggsave("living_conditions_unhcr.png", plot, 
#        width = 12, height = 8, dpi = 300, bg = "white")

# Display summary statistics
cat("\n=== Data Summary ===\n")
cat("Date range:", as.character(min(df$interviewdate)), "to", as.character(max(df$interviewdate)), "\n")
cat("Total interviews:", nrow(df), "\n")
cat("Number of 2-month periods:", nrow(period_data), "\n")
cat("\n2-Month Period Summary:\n")
print(period_data)
cat("\nOverall statistics:\n")
cat("Total score across all periods:", sum(period_data$total_score), "\n")
cat("Average period total:", round(mean(period_data$total_score), 1), "\n")
cat("Highest period total:", max(period_data$total_score), "in", period_data$period_label[which.max(period_data$total_score)], "\n")
cat("Lowest period total:", min(period_data$total_score), "in", period_data$period_label[which.min(period_data$total_score)], "\n")
cat("Average observations per period:", round(mean(period_data$observation_count), 1), "\n")



# df <- df %>%
#   mutate(interviewdate = as.Date(start),
#          year_month = floor_date(interviewdate, "month")) %>%
#   mutate(
#     # Create 2-month periods
#     period_num = case_when(
#       month(interviewdate) %in% c(4, 5) ~ 1,    # Apr-May
#       month(interviewdate) %in% c(6, 7) ~ 2,    # Jun-Jul
#       month(interviewdate) %in% c(8, 9) ~ 3,    # Aug-Sep
#       month(interviewdate) %in% c(10, 11) ~ 4,  # Oct-Nov
#       month(interviewdate) %in% c(12, 1) ~ 5,   # Dec-Jan
#       month(interviewdate) %in% c(2, 3) ~ 6,    # Feb-Mar
#       TRUE ~ NA_real_
#     ),
#     period_label = case_when(
#       period_num == 1 ~ "Apr-May 2023",
#       period_num == 2 ~ "Jun-Jul 2023", 
#       period_num == 3 ~ "Aug-Sep 2023",
#       period_num == 4 ~ "Oct-Nov 2023",
#       period_num == 5 ~ "Dec 2023-Jan 2024",
#       period_num == 6 ~ "Feb-Mar 2024",
#       TRUE ~ "Unknown"
#     )
#   )

# Sum living conditions scores by 2-month periods
period_data <- df %>%
  group_by(period_num, period_label) %>%
  summarise(
    total_score = sum(asset_score, na.rm = TRUE),
    observation_count = n(),
    avg_score = round(mean(asset_score, na.rm = TRUE), 2),
    .groups = 'drop'
  ) %>%
  arrange(period_num) 

# UNHCR color palette
unhcr_blue <- "#0072BC"
unhcr_light_blue <- "#338EC9"
unhcr_grey <- "#666666"

# Create the plot
plot <- period_data %>%
  ggplot(aes(x = reorder(period_label, period_num), y = avg_score)) +
  
  # Add columns/bars
  geom_col(fill = unhcr_blue, alpha = 0.8, width = 0.7) +
  
  # Add connecting line
  geom_line(aes(group = 1), color = unhcr_light_blue, size = 1.2) +
  
  # Add points on top of bars
  geom_point(color = unhcr_blue, size = 3) +
  
  # Add text labels for observation counts on top of bars
  geom_text(aes(label = paste("n =", observation_count)), 
            vjust = -0.5, color = unhcr_grey, size = 3.5, fontface = "bold") +
  
  # Add text labels for total scores inside bars
  geom_text(aes(label = avg_score), 
            vjust = 1.5, color = "white", size = 4, fontface = "bold") +
  
  # Customize scales
  scale_y_continuous(expand = expansion(mult = c(0, 0.1))) +
  
  # Add labels
  labs(title = "Asset Scores by 2-Month Periods",
      #  subtitle = paste("Aggregated from", nrow(df), "interviews across", nrow(period_data), "periods in 2023"),
       x = "Time Period",
       y = "Total Asset Score"
       ) +
  
  # Apply UNHCR-inspired theme
  theme_minimal() +
  theme(
    # Plot background
    plot.background = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    
    # Grid lines
    panel.grid.major = element_line(color = "#E8E8E8", size = 0.5),
    panel.grid.minor = element_line(color = "#F5F5F5", size = 0.25),
    
    # Text elements
    plot.title = element_text(color = unhcr_blue, size = 16, face = "bold",
                             margin = margin(b = 5)),
    plot.subtitle = element_text(color = unhcr_grey, size = 12,
                                margin = margin(b = 15)),
    axis.title = element_text(color = unhcr_grey, size = 11, face = "bold"),
    axis.text = element_text(color = unhcr_grey, size = 10),
    plot.caption = element_text(color = unhcr_grey, size = 9, 
                               hjust = 0, margin = margin(t = 15)),
    
    # Axis lines
    axis.line = element_line(color = unhcr_grey, size = 0.5),
    
    # Margins
    plot.margin = margin(20, 20, 20, 20),
    
    # X-axis labels (no rotation needed for fewer periods)
    axis.text.x = element_text(hjust = 0.5)
  )

# Display the plot
print(plot)

# Optional: Save the plot
# ggsave("living_conditions_unhcr.png", plot, 
#        width = 12, height = 8, dpi = 300, bg = "white")

# Display summary statistics
cat("\n=== Data Summary ===\n")
cat("Date range:", as.character(min(df$interviewdate)), "to", as.character(max(df$interviewdate)), "\n")
cat("Total interviews:", nrow(df), "\n")
cat("Number of 2-month periods:", nrow(period_data), "\n")
cat("\n2-Month Period Summary:\n")
print(period_data)
cat("\nOverall statistics:\n")
cat("Total score across all periods:", sum(period_data$total_score), "\n")
cat("Average period total:", round(mean(period_data$total_score), 1), "\n")
cat("Highest period total:", max(period_data$total_score), "in", period_data$period_label[which.max(period_data$total_score)], "\n")
cat("Lowest period total:", min(period_data$total_score), "in", period_data$period_label[which.min(period_data$total_score)], "\n")
cat("Average observations per period:", round(mean(period_data$observation_count), 1), "\n")




###


t.test(asset_score ~ period_num , data = df)
