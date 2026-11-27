rm(list = ls())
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


# Call import_lato() after loading unhcrthemes
import_lato()

main_rms = read_excel("survey_data/main_cleaned.xlsx")%>% 
  mutate(start = as.POSIXct(format(start), tz = "UTC"),
        end = as.POSIXct(format(end), tz = "UTC")
        )

rms_gps = read.csv("survey_data/main_onlygps(Sheet1).csv") %>% 
  select(start, end, X_geopoint_longitude, X_geopoint_latitude, X_geopoint_altitude, geopoint, X_geopoint_precision, X_uuid) %>% 
  mutate(start = as.POSIXct(format(start), tz = "UTC"),
        end = as.POSIXct(format(end), tz = "UTC")
        )

# merge the two files
main_rms = left_join(main_rms,rms_gps,by=c('start','end'))
main_rms_key_vars = main_rms %>%  select(start, end, interviewdate, pop_groups, X_geopoint_longitude, X_geopoint_latitude) %>% 
  mutate(id = seq(1,dim(main_rms)[1],1)) %>%  # create a simple for each obs
  mutate(start = as.Date(start),
         end = as.Date(end)
  )



###CHECK ASSETS ACROSS GROUPS BEFORE DOING ANY WI CALCULATION (file check.R)

#DATA CLEANING
region_map <- read_excel("survey_data/regions.xlsx") 
# main_rms <- main_rms %>%
#   left_join(region_map, by = "Intro_camp_label") %>%
#   rename(Region = region)


#create time variable
# if DWA03a == 1 it is minutes 2 it is hours.

main_rms <- main_rms %>% #select(DWA03a,DWA03b) %>% 
  mutate(DWA03a = as.numeric(as.character(DWA03a)),
         DWA03b = as.numeric(as.character(DWA03b)),
         DWA03_hours = ifelse(DWA03a==2,DWA03b,NA_real_),
         DWA03_minutes = ifelse(DWA03a==1,DWA03b,NA_real_),
         time_to_access_water_min = sum(DWA03_hours * 60, DWA03_minutes, na.rm = TRUE)
    )

main_rms = main_rms %>% 
  rowwise() %>% 
  mutate(time_to_access_water_min = sum(DWA03_hours * 60, DWA03_minutes, na.rm = TRUE))

#optional: create aggregate variables for improved drinking water, sanitation, clean cooking fuel (if dataset already has aggregates, skip this step)
main_rms <- main_rms %>%
  mutate(DWA01 = as.numeric(DWA01),
    Improved_dw = case_when(
      DWA01 %in% c(11, 12, 13, 14, 21, 31, 41, 51, 61, 71, 72, 91, 92) ~ 1,
      DWA01 %in% c(32, 42, 62, 81, 96) ~ 0,
      TRUE ~ NA_real_  # assigns NA if DWA01 has a value not in either list
    ),
    DWA01 = as.numeric(DWA01),
    Improved_dw_Loc = case_when(
      DWA01 %in% c(11, 12) ~ 1, #Assigns 1 if piped into dwelling/yard/plot
      DWA01 %in% c(13, 14, 21, 31, 41, 51) & DWA02 %in% c(1, 2) ~ 1, #Assigns 1 if other source located in HH dwelling or plot
      DWA01 %in% c(13, 14, 21, 31, 41, 51) & DWA02 == 3 ~ 0#Assigns 0 if other source located elsewhere
    ),
    Improved_dw_access = case_when(
      DWA01 %in% c(11, 12, 91, 92) ~ 1,  # Improved source: piped, bottled, sachets
      DWA01 %in% c(13, 14, 21, 31, 41, 51, 61, 71, 72) &
        (
          ((DWA03_hours * 60 + DWA03_minutes) < 30) #| 
            #BD22 == 1
        ) ~ 1,  # Other improved source reachable < 30 min OR water delivered to dwelling
      TRUE ~ 0  # All others
    ),
    Improved_dw_final = case_when(
      Improved_dw == 1 & (Improved_dw_Loc == 1 | Improved_dw_access == 1)~ 1, #Assigns 1 when an improved water source is located on premises or reachable in less than 30 min. 
      TRUE ~ 0
    ),
    TOI01 = as.numeric(TOI01),
    Improved_san = case_when(
      TOI01 %in% c(11, 12, 13, 14, 18, 21, 22, 31) ~ 1,
      TOI01 %in% c(23, 41, 51, 95, 96) ~ 0,
      TRUE ~ NA_real_  # assigns NA if TOI01 has a value not in either list
    ),
    
    COOK01 = as.numeric(COOK01),
    COOK02 = as.numeric(COOK02),
    COOK03 = as.numeric(COOK03),
    Clean_cookingfuel = case_when(
      #COOK01 == 0 ~ 0,                 #no food/drink consumed in household
      COOK02 %in% c(1,2,3,4,5) ~ 1,    #solar cooker, electric stove, piped natural gas stove, biogas stove ,lpg/cooking gas stove
      COOK03 %in% c(1,11,95)~1,
      COOK03 %in% c(2,3,4,5,6,7,8,9,10,12,13,14,96)~0,
      (COOK02 %in% c(c(6,7,8,9,10,11,96)))~0,
      TRUE ~ NA_real_
    ),
    
    TOI05 = as.numeric(TOI05),
    TOI01 = as.numeric(TOI01),
    shared_san_facility = case_when(
      TOI05 %in% c(1)~1,
      TOI05 %in% c(0,98)~0,
      TOI01 %in% c(95,96) ~ 0
    ),
    
    LIGHT01 = as.numeric(LIGHT01),
    LIGHT03 = as.numeric(LIGHT03),
    LIGHT04 = as.numeric(LIGHT04),
    #Proportion of households with access to electricity from TIER 1 or above
    electricity = case_when(
      (LIGHT03 %in% c(1,2) & (LIGHT05_11 >= 1 & LIGHT05_11 != 98)) ~ 1, #If the main source of electricity is national gird or mini-grid which is available at least 1 hour every evening, then Capacity is above tier 1.  
      LIGHT03 %in% c(3,5,6) & LIGHT04 %in% c(1, 2, 3, 4, 5, 6, 7) ~ 1, #If the main source of electricity is solar home system, electric generator or rechargeable batter & the household is able to power at least a small device, then Capacity is above tier 1.
      LIGHT03 == 4 & LIGHT04 %in% c(1, 2)  ~ 1, # If households use a solar lantern, can power either a mobile charger or radio, and use multiple light bulbs, capacity tier is at least 1. 
      TRUE ~ 0 #All other cases, capacity of electricity is below tier 1. 
    ),
    DWE05 = as.numeric(DWE05),
    hh_size_001 = as.numeric(hh_size_001),
    #Crowding (more than 3 household members sleeping in one room)
    memsleep = ifelse(is.na(hh_size_001) | is.na(DWE05) | DWE05 == 0, hh_size_001/1, hh_size_001 / DWE05),
    crowding_cat = ifelse(memsleep > 3, 1, 0)
  )

common_variables = c('DWA01','DWA02','LIGHT03','TOI01','COOK01','COOK02','COOK03','DWE06_land','DWE06a_land')
rename_common_variables = c("drinking_water_source",'drinking_water_location', 'electicity_or_light_source_most_used',
                            'main_toilet_facility', 'cooking_at_hh_level','hh_cooking_source','hh_cooking_fuel',
                            'land_ownership', 'landownership_legal_docs'
                            )



common_variables_df <- main_rms %>%
  select(all_of(common_variables)) %>%
  setNames(rename_common_variables) %>%
  mutate(  # Combine all recodings into one mutate for efficiency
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
      drinking_water_source == 1 ~ "Piped Into Dwelling",
      drinking_water_source == 2 ~ "Piped Into Yard/Plot",
      drinking_water_source == 3 ~ "Piped To Neighbor",
      drinking_water_source == 4 ~ "Public Tap/Standpipe",
      drinking_water_source == 5 ~ "Tube Well/Borehole",
      drinking_water_source == 6 ~ "Protected Dug Well",
      drinking_water_source == 7 ~ "Unprotected Dug Well",
      drinking_water_source == 8 ~ "Protected Spring",
      drinking_water_source == 9 ~ "Unprotected Spring",
      drinking_water_source == 10 ~ "Rain Water Collection",
      drinking_water_source == 11 ~ "Tanker Truck/Water Vendor",
      drinking_water_source == 12 ~ "Cart With Small Tank/Drum",
      drinking_water_source == 13 ~ "Surface Water (River, Stream, Pond, Dam, Canal)",
      drinking_water_source == 14 ~ "Bottled Water",
      drinking_water_source == 15 ~ "Sachet Water",
      drinking_water_source == 16 ~ "Water Kiosk",
      drinking_water_source == 96 ~ "Other (Specify)",
      drinking_water_source == 98 ~ "Don't Know",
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
      cooking_at_hh_level == 0 ~ "No",
      TRUE ~ as.character(cooking_at_hh_level)
    ),
    landownership_legal_docs = case_when(
      landownership_legal_docs == 1 ~ "Yes",
      landownership_legal_docs == 0 ~ "No",
      landownership_legal_docs == 98 ~ "Don't know",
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
      main_toilet_facility == 1 ~ "Flush/pour flush to the piped sewer system",
      main_toilet_facility == 2 ~ "Flush/pour-flush to septic tank",
      main_toilet_facility == 3 ~ "Flush/pour-flush to pit latrine",
      main_toilet_facility == 4 ~ "Flush/pour-flush to open drain",
      main_toilet_facility == 5 ~ "Flush/pour-flush to don't know where",
      main_toilet_facility == 6 ~ "Ventilated improved pit latrine",
      main_toilet_facility == 7 ~ "Pit latrine with slab",
      main_toilet_facility == 8 ~ "Pit latrine without slab/open pit",
      main_toilet_facility == 9 ~ "Composting toilet",
      main_toilet_facility == 10 ~ "Bucket",
      main_toilet_facility == 11 ~ "Hanging toilet/hanging latrine",
      main_toilet_facility == 12 ~ "No facility/bush/field",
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
      hh_cooking_source == 8 ~ "Moveable firepan",
      hh_cooking_source == 9 ~ "Three stone stove/open fire",
      hh_cooking_source == 10 ~ "Liquid fuel stove",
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

#  Create Subset and Handle Missing Values
main_rms_subset <- main_rms %>%
  select(
    Improved_dw, Improved_dw_final, electricity, shared_san_facility, Improved_san,
    crowding_cat, Clean_cookingfuel, time_to_access_water_min, hh_size_001
  ) %>%
  cbind(main_rms_key_vars, common_variables_df, .)  # Bind key vars, common df, and indicators

# Calculate missing counts and proportions (>20%)
missing_counts <- main_rms_subset %>%
  summarise_all(~ sum(is.na(.))) %>%
  pivot_longer(everything(), names_to = "column", values_to = "count_missing") %>%
  mutate(prop = round(count_missing / nrow(main_rms_subset) * 100, 2)) %>%
  filter(prop > 20)

# Remove high-missing columns
# main_rms_subset <- main_rms_subset %>% select(-all_of(missing_counts$column))

# Output: Number of selected variables
cat("No. of selected variables: ", ncol(main_rms_subset), "\n")

main_rms_subset$lat = main_rms_subset$X_geopoint_latitude
main_rms_subset$lon = main_rms_subset$X_geopoint_longitude

main_rms_subset <- main_rms_subset |> 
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
                
)|> 
  filter(!is.na(lon)) |> 
  filter(!is.na(lat))


# Calculate living_conditions_score
living_conditions_index = main_rms_subset[,c('Improved_dw' , 'Improved_dw_final', 'electricity' , 
                          'Clean_cookingfuel', 'Improved_san','crowding_cat')]
main_rms_subset$living_conditions_score <- rowSums(living_conditions_index, na.rm = TRUE)
main_rms_subset$living_conditions_category = ifelse(main_rms_subset$living_conditions_score>=2,'Good','Poor')


# Replace NA on the derived variables with 0


# # Custom color palette
# custom_colors <- c("Refugee returnees" = "#5394b0ff", "IDPs" = "#2cb4eeff")

# # Missing values by population group
# missing_by_group <- main_rms_subset %>%
#   group_by(pop_groups) %>%
#   summarise(across(everything(), ~sum(is.na(.)))) %>%
#   pivot_longer(-pop_groups, names_to = "variable", values_to = "n_missing") %>%
#   group_by(pop_groups) %>%
#   mutate(
#     group_n = ifelse(pop_groups == "Refugee returnees", 
#                      sum(main_rms_subset$pop_groups == "Refugee returnees"),
#                      sum(main_rms_subset$pop_groups == "IDPs")),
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



# write.csv(main_rms_subset,'aligned_data/main_rms_subset.csv',row.names = F)


