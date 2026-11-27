

rm(list=ls())
# List of packages to load
pkgs <- c(
  "haven", "forcats", "sf", "readxl", "writexl", "viridis", "dplyr", "tidyr",
  "stringi", "foreign", "modelsummary", "stargazer", "broom", "labelled",
  "psych", "factoextra", "mice", "fastDummies", "gridExtra", "unhcrthemes",
  "GPArotation", "Hmisc", "gt", "webshot2",  "tidyverse",
  "kableExtra",  "corrplot",  "naniar",  "VIM",  "car",  "rstatix",  "ggpubr",
  "broom",  "effectsize",  "scales",  "patchwork",  "gt",  "gtsummary",  "modelsummary"
)
# Install missing packages and load all packages
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))



main <- read.csv("survey_data/UNHCR_SSD_2023_FDS_data_main_v2.1.csv") %>% 
  mutate(pop_groups = case_when(
    Intro_07_1 == 1 ~ "refugee",
    Intro_07_1 == 2 ~ "asylum-seeker",
    Intro_07_1 == 3 ~ "host community member",
    Intro_07_1 == 4 ~ "returnee Refugees",
    Intro_07_1 == 5 ~ "idp/idp returnee",
    TRUE ~ as.character(Intro_07_1)  
  ))


fds_gps = read.csv("survey_data/FDS_SSD_2023_geopoints_and_IDs.csv") # with GPS

# merge the two files
main = left_join(main,fds_gps,by=c('ID'))


main_fds_key_vars = main %>%  select(ID, start, end, Intro_camp_label, pop_groups, X_Final_04_longitude, X_Final_04_latitude,'Region' )

###CHECK ASSETS ACROSS GROUPS BEFORE DOING ANY WI CALCULATION (file check.R)

#DATA CLEANING
region_map <- read_excel("survey_data/regions.xlsx") 
main <- main %>%
  left_join(region_map, by = "Intro_camp_label") %>%
  rename(Region = region)

#optional: create aggregate variables for improved drinking water, sanitation, clean cooking fuel (if dataset already has aggregates, skip this step)
main <- main %>%
  mutate(
    Improved_dw = case_when(
      BD01 %in% c(11, 12, 13, 14, 21, 31, 41, 51, 61, 71, 72, 91, 92) ~ 1,
      BD01 %in% c(32, 42, 62, 81, 96) ~ 0,
      TRUE ~ NA_real_  # assigns NA if BD01 has a value not in either list
    ),
    Improved_dw_Loc = case_when(
      BD01 %in% c(11, 12) ~ 1, #Assigns 1 if piped into dwelling/yard/plot
      BD01 %in% c(13, 14, 21, 31, 41, 51) & BD01a %in% c(1, 2) ~ 1, #Assigns 1 if other source located in HH dwelling or plot
      BD01 %in% c(13, 14, 21, 31, 41, 51) & BD01a == 3 ~ 0#Assigns 0 if other source located elsewhere
    ),
    Improved_dw_access = case_when(
      BD01 %in% c(11, 12, 91, 92) ~ 1,  # Improved source: piped, bottled, sachets
      BD01 %in% c(13, 14, 21, 31, 41, 51, 61, 71, 72) &
        (
          ((BD20_2_hours * 60 + BD20_2_minutes) < 30) | 
            BD22 == 1
        ) ~ 1,  # Other improved source reachable < 30 min OR water delivered to dwelling
      TRUE ~ 0  # All others
    ),
    Improved_dw_final = case_when(
      Improved_dw == 1 & (Improved_dw_Loc == 1 | Improved_dw_access == 1)~ 1, #Assigns 1 when an improved water source is located on premises or reachable in less than 30 min. 
      TRUE ~ 0
    ),
    Improved_san = case_when(
      SAN01 %in% c(11, 12, 13, 14, 18, 21, 22, 31) ~ 1,
      SAN01 %in% c(23, 41, 51, 95, 96) ~ 0,
      TRUE ~ NA_real_  # assigns NA if SAN01 has a value not in either list
    ),
    
    Clean_cookingfuel = case_when(
      HC01 == 2 ~ 0,                 #no food/drink consumed in household
      HC02 %in% c(1,2,3,4,5) ~ 1,    #solar cooker, electric stove, piped natural gas stove, biogas stove ,lpg/cooking gas stove
      HC04 %in% c(1,11,95)~1,
      HC04 %in% c(2,3,4,5,6,7,8,9,10,12,13,14,96)~0,
      (HC02 %in% c(c(6,7,8,9,10,11,96)))~0,
      TRUE ~ NA_real_
    ),
    
    shared_san_facility = case_when(
      SAN05 %in% c(1)~1,
      SAN05 %in% c(2,98)~0,
      SAN01 %in% c(95,96) ~ 0
    ),
    
    #Proportion of households with access to electricity from TIER 1 or above
    electricity = case_when(
      (HE01 %in% c(1,2) & (HE05_hours >= 1 & HE05_hours != 98)) ~ 1, #If the main source of electricity is national gird or mini-grid which is available at least 1 hour every evening, then Capacity is above tier 1.  
      HE01 %in% c(3,5,6) & HE02a %in% c("A", "B", "C", "D", "E", "F", "G") ~ 1, #If the main source of electricity is solar home system, electric generator or rechargeable batter & the household is able to power at least a small device, then Capacity is above tier 1.
      HE01 == 4 & HE02a %in% c("A", "B")  ~ 1, # If households use a solar lantern, can power either a mobile charger or radio, and use multiple light bulbs, capacity tier is at least 1. 
      TRUE ~ 0 #All other cases, capacity of electricity is below tier 1. 
    ),
    #Crowding (more than 3 household members sleeping in one room)
    memsleep = ifelse(is.na(number_of_hhmembers) | is.na(HH14) | HH14 == 0, number_of_hhmembers/1, number_of_hhmembers / HH14),
    crowding_cat = ifelse(memsleep > 3, 1, 0)
  )

main = main %>% 
  rowwise() %>% 
  mutate(time_to_access_water_min = sum(BD20_2_hours * 60, BD20_2_minutes, na.rm = TRUE))

common_variables = c('BD01','BD01a','HE01','SAN01','HC01','HC02','HC04','Land01','Land02')
rename_common_variables = c('drinking_water_source', 'drinking_water_location', 
                            'electicity_or_light_source_most_used',
                            'main_toilet_facility', 'cooking_at_hh_level','hh_cooking_source',
                            'hh_cooking_fuel','land_ownership', 'landownership_legal_docs'
                            )
common_variables_df <- main %>%
  select(all_of(common_variables)) %>%
  setNames(rename_common_variables) %>%
  mutate(  # Combine all recodings
    land_ownership = case_when(
      land_ownership == 1 ~ "Respondent or another HH member",
      land_ownership == 2 ~ "Unrelated Person",
      land_ownership == 3 ~ "Friend Or Relative",
      land_ownership == 4 ~ "NGO/Non-Religious Charity",
      land_ownership == 5 ~ "Government Agency Or Municipality",
      land_ownership == 6 ~ "UNHCR",
      land_ownership == 7 ~ "Religious Organization/ Charity",
      land_ownership == 8 ~ "Foreign Government",
      land_ownership == 9 ~ "Unowned/Squatting",
      land_ownership == 96 ~ "Other (Specify)",
      land_ownership == 98 ~ "Don't know",
      land_ownership == 99 ~ "Prefer not to respond",
      TRUE ~ as.character(land_ownership)
    ),
    drinking_water_source = case_when(
      drinking_water_source == 11 ~ "Piped Into Dwelling",
      drinking_water_source == 12 ~ "Piped Into Yard/Plot",
      drinking_water_source == 13 ~ "Piped To Neighbor",
      drinking_water_source == 14 ~ "Public Tap/Standpipe",
      drinking_water_source == 21 ~ "Tube Well/Borehole",
      drinking_water_source == 31 ~ "Protected Dug Well",
      drinking_water_source == 32 ~ "Unprotected Dug Well",  # Fixed to standard label
      drinking_water_source == 41 ~ "Protected Spring",      # Fixed capitalization
      drinking_water_source == 42 ~ "Unprotected Spring",
      drinking_water_source == 51 ~ "Rain Water Collection",
      drinking_water_source == 61 ~ "Tanker Truck/Water Vendor",
      drinking_water_source == 62 ~ "Tanker-truck from unprotected source",
      drinking_water_source == 71 ~ "Cart With Small Tank/Drum",
      drinking_water_source == 72 ~ "Water Kiosk",
      drinking_water_source == 81 ~ "Surface Water (River, Stream, Pond, Dam, Canal)",
      drinking_water_source == 91 ~ "Bottled Water",
      drinking_water_source == 92 ~ "Sachet Water",
      drinking_water_source == 96 ~ "Other (Specify)",
      drinking_water_source == 98 ~ NA_character_,
      TRUE ~ as.character(drinking_water_source)
    ),
    drinking_water_location = case_when(
      drinking_water_location == 1 ~ "In Own Dwelling",
      drinking_water_location == 2 ~ "In Own Yard/Plot",
      drinking_water_location == 3 ~ "Elsewhere",
      TRUE ~ as.character(drinking_water_location)
    ),
    cooking_at_hh_level = case_when(
      cooking_at_hh_level == 1 ~ "Yes",
      cooking_at_hh_level == 2 ~ "No",
      cooking_at_hh_level == 3 ~ "No appliances in the household",
      TRUE ~ as.character(cooking_at_hh_level)
    ),
    landownership_legal_docs = case_when(
      landownership_legal_docs == 1 ~ "Yes",
      landownership_legal_docs == 2 ~ "No",
      landownership_legal_docs == 98 ~ "Don't know",
      landownership_legal_docs == 99 ~ "refuse to answer",
      TRUE ~ as.character(landownership_legal_docs)
    ),
    electicity_or_light_source_most_used = case_when(
      electicity_or_light_source_most_used == 0 ~ "No electricity in household",
      electicity_or_light_source_most_used == 1 ~ "National grid connection from [COMPANY]",
      electicity_or_light_source_most_used == 2 ~ "Local mini grid",
      electicity_or_light_source_most_used == 3 ~ "Solar home system",
      electicity_or_light_source_most_used == 4 ~ "Solar lantern",
      electicity_or_light_source_most_used == 5 ~ "Electric generator",
      electicity_or_light_source_most_used == 6 ~ "Rechargeable battery",
      electicity_or_light_source_most_used == 7 ~ "Dry cell battery / torch",
      electicity_or_light_source_most_used == 96 ~ "Other, specify",
      electicity_or_light_source_most_used == 98 ~ "Don't know",
      TRUE ~ as.character(electicity_or_light_source_most_used)
    ),
    main_toilet_facility = case_when(
      main_toilet_facility == 11 ~ "Flush/pour flush to the piped sewer system",
      main_toilet_facility == 12 ~ "Flush/pour-flush to septic tank",
      main_toilet_facility == 13 ~ "Flush/pour-flush to pit latrine",
      main_toilet_facility == 14 ~ "Flush/pour-flush to open drain",
      main_toilet_facility == 18 ~ "Flush/pour-flush to don't know where",
      main_toilet_facility == 21 ~ "Ventilated improved pit latrine",
      main_toilet_facility == 22 ~ "Pit latrine with slab",
      main_toilet_facility == 23 ~ "Pit latrine without slab/open pit",
      main_toilet_facility == 31 ~ "Composting toilet",
      main_toilet_facility == 41 ~ "Bucket",
      main_toilet_facility == 51 ~ "Hanging toilet/hanging latrine",
      main_toilet_facility == 95 ~ "No facility/bush/field",
      main_toilet_facility == 96 ~ "Other (Specify)",
      TRUE ~ as.character(main_toilet_facility)
    ),
    hh_cooking_source = case_when(
      hh_cooking_source == 1 ~ "Solar cooker (thermal energy from the sun, not solar panels)",
      hh_cooking_source == 2 ~ "Electric stove",
      hh_cooking_source == 3 ~ "Piped natural gas stove",
      hh_cooking_source == 4 ~ "Biogas stove",
      hh_cooking_source == 5 ~ "Liquefied petroleum gas (LPG)/ cooking gas stove",
      hh_cooking_source == 6 ~ "Manufactured solid fuel stove",
      hh_cooking_source == 7 ~ "Traditional solid fuel stove (non-manufactured)",
      hh_cooking_source == 8 ~ "Liquid fuel stove",  # Fixed typo
      hh_cooking_source == 9 ~ "Moveable firepan",
      hh_cooking_source == 10 ~ "Three stone stove/open fire",
      hh_cooking_source == 11 ~ "Build stove with bricks and/or mud",
      hh_cooking_source == 96 ~ "Other, specify",
      TRUE ~ as.character(hh_cooking_source)
    ),
    hh_cooking_fuel = case_when(
      hh_cooking_fuel == 1 ~ "Alcohol/ethanol",
      hh_cooking_fuel == 2 ~ "Gasoline/diesel (not in generator)",
      hh_cooking_fuel == 3 ~ "Kerosene/paraffin",
      hh_cooking_fuel == 4 ~ "Coal/lignite unprocessed",
      hh_cooking_fuel == 5 ~ "Coal/lignite briquettes/pellets",
      hh_cooking_fuel == 6 ~ "Charcoal unprocessed",
      hh_cooking_fuel == 7 ~ "Charcoal briquettes/pellets",
      hh_cooking_fuel == 8 ~ "Wood",
      hh_cooking_fuel == 9 ~ "Agricultural or crop residue/grass/ straw/ shrubs/ corn cobs",
      hh_cooking_fuel == 10 ~ "Animal waste/dung",
      hh_cooking_fuel == 11 ~ "Processed biomass pellets/briquettes",
      hh_cooking_fuel == 12 ~ "Woodchips",
      hh_cooking_fuel == 13 ~ "Garbage/plastic",
      hh_cooking_fuel == 14 ~ "Sawdust",
      hh_cooking_fuel == 96 ~ "Other, specify",
      TRUE ~ as.character(hh_cooking_fuel)
    )
  )

# Create Subset and Handle Missing Values
main_fds_subset <- main %>%
  select(
    Improved_dw, Improved_dw_final, electricity, shared_san_facility, Improved_san,
    crowding_cat, Clean_cookingfuel, time_to_access_water_min, number_of_hhmembers
  )

main_fds_subset1 <- cbind(main_fds_key_vars, common_variables_df, main_fds_subset)

# Calculate missing counts and proportions (>20%)
missing_counts <- main_fds_subset1 %>%
  summarise_all(~ sum(is.na(.))) %>%
  pivot_longer(everything(), names_to = "column", values_to = "count_missing") %>%
  mutate(prop = round(count_missing / nrow(main_fds_subset1) * 100, 2)) %>%
  filter(prop > 20)

# Remove high-missing columns
# main_fds_subset1 <- main_fds_subset1 %>% select(-all_of(missing_counts$column))

# Output: Number of selected variables
cat("No. of selected variables: ", ncol(main_fds_subset1), "\n")

main_fds_subset1$lat = main_fds_subset1$X_Final_04_latitude
main_fds_subset1$lon = main_fds_subset1$X_Final_04_longitude
#main_fds_subset1$date_diff = as.Date(main_fds_subset1$end)-as.Date(main_fds_subset1$start)
main_fds_subset1$interviewdate = main_fds_subset1$start
main_fds_subset1$id = main_fds_subset1$ID
main_fds_subset1$Region = main_fds_subset1$Region

main_fds_subset1 <- main_fds_subset1 |> 
  mutate(Improved_dw = ifelse(is.na(Improved_dw),0,Improved_dw),
        Improved_dw_final = ifelse(is.na(Improved_dw_final),0,Improved_dw_final),
        Improved_san = ifelse(is.na(Improved_san),0,Improved_san),
        shared_san_facility = ifelse(is.na(shared_san_facility),0,shared_san_facility),
        hh_cooking_fuel = ifelse(is.na(hh_cooking_fuel),0,hh_cooking_fuel),
        hh_cooking_source = ifelse(is.na(hh_cooking_source),0,hh_cooking_source),
        Clean_cookingfuel = ifelse(is.na(Clean_cookingfuel),0,Clean_cookingfuel),
        cooking_at_hh_level = ifelse(is.na(cooking_at_hh_level),0,cooking_at_hh_level),
        crowding_cat = ifelse(is.na(crowding_cat),0,crowding_cat),
        drinking_water_source = ifelse(is.na(drinking_water_source),0,drinking_water_source),
        main_toilet_facility = ifelse(is.na(main_toilet_facility),0,main_toilet_facility),
                
) |> 
  filter(!is.na(lon)) |> 
  filter(!is.na(lat))


# Calculate living_conditions_score
living_conditions_index = main_fds_subset1[,c('Improved_dw' , 'Improved_dw_final', 'electricity' , 
                          'Clean_cookingfuel', 'Improved_san','crowding_cat')]
main_fds_subset1$living_conditions_score <- rowSums(living_conditions_index, na.rm = TRUE)
main_fds_subset1$living_conditions_category = ifelse(main_fds_subset1$living_conditions_score>=2,'Good','Poor')
# PC1 proportion variance: 27.39%
#  tied scores: 1928
# asset_score = main_fds_subset1 |> select(starts_with("Assets"))
# main_fds_subset1$asset_score = rowSums(asset_score, na.rm = TRUE)


# Replace NA on the derived variables with 0


# # Custom color palette
# custom_colors <- c("Refugee returnees" = "#5394b0ff", "IDPs" = "#2cb4eeff")

# # Missing values by population group
# missing_by_group <- main_fds_subset1 %>%
#   group_by(pop_groups) %>%
#   summarise(across(everything(), ~sum(is.na(.)))) %>%
#   pivot_longer(-pop_groups, names_to = "variable", values_to = "n_missing") %>%
#   group_by(pop_groups) %>%
#   mutate(
#     group_n = ifelse(pop_groups == "Refugee returnees", 
#                      sum(main_fds_subset1$pop_groups == "Refugee returnees"),
#                      sum(main_fds_subset1$pop_groups == "IDPs")),
#     pct_missing = round(n_missing / group_n * 100, 2)
#   ) %>%
#   select(-group_n)

# # Visualization of missing patterns
# missing_group_plot <- missing_by_group %>%
#   filter(pct_missing > 0) %>%
#   ggplot(aes(x = reorder(variable, pct_missing), y = pct_missing, fill = pop_groups)) +
#   geom_bar(stat = "identity", position = "dodge", alpha = 0.8) +
#   coord_flip() +
#   scale_fill_manual(values = custom_colors) +
#   scale_y_continuous(labels = percent_format(scale = 1)) +
#   labs(
#     title = "Missing Values Comparison Between Population Groups",
#     x = NULL,
#     y = "Percentage Missing",
#     fill = "Population Group"
#   ) +
#   theme(legend.position = "bottom")

# print(missing_group_plot)


#write.csv(main_fds_subset1,'aligned_data/main_fds_subset1.csv',row.names = F)


