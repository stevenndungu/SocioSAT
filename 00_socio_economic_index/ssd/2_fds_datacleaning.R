#%%
# rm(list = ls())

# List of packages to load
pkgs <- c(
  "haven", "forcats", "sf", "readxl", "writexl", "viridis", "dplyr", "tidyr",
  "stringi", "foreign", "modelsummary", "stargazer", "broom", "labelled",
  "psych", "factoextra", "mice", "fastDummies", "gridExtra", "unhcrthemes",
  "GPArotation", "Hmisc", "gt", "webshot2"
)

# Install missing packages and load all packages
invisible(lapply(pkgs, function(pkg) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}))


main_ssd <- read.csv("survey_data/UNHCR_SSD_2023_FDS_data_main_v2.1.csv") %>% 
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
main_ssd = left_join(main_ssd,fds_gps,by=c('ID'))


main_ssd_fds_key_vars = main_ssd %>%  select(ID, start, end, Intro_camp_label, pop_groups, X_Final_04_longitude, X_Final_04_latitude)

###CHECK ASSETS ACROSS GROUPS BEFORE DOING ANY WI CALCULATION (file check.R)

#DATA CLEANING
# 

# region_map <- read_excel("wealthindex/regions.xlsx") 
region_map <- read_excel("survey_data/regions.xlsx")
main_ssd <- main_ssd %>%
  left_join(region_map, by = "Intro_camp_label") %>%
  rename(Region = region)

#optional: create aggregate variables for improved drinking water, sanitation, clean cooking fuel (if dataset already has aggregates, skip this step)
main_ssd <- main_ssd %>%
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

main_ssd = main_ssd %>% 
  rowwise() %>% 
  mutate(time_to_access_water_min = sum(BD20_2_hours * 60, BD20_2_minutes, na.rm = TRUE))

common_variables = c('BD01','BD01a','HE01','SAN01','HC01','HC02','HC04','Land01','Land02')
rename_common_variables = c('drinking_water_source', 'drinking_water_location', 'electicity_or_light_source_most_used',
                            'main_toilet_facility', 'cooking_at_hh_level','hh_cooking_source','hh_cooking_fuel',
                            'land_ownership', 'landownership_legal_docs'
                            )

common_variables_df = main_ssd %>% select(all_of(common_variables))
names(common_variables_df) = rename_common_variables



common_variables_df <- common_variables_df %>%
  mutate(land_ownership = case_when(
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
  ))

common_variables_df <- common_variables_df %>%
  mutate(drinking_water_source = case_when(
    drinking_water_source == 11 ~ "Piped Into Dwelling",
    drinking_water_source == 12 ~ "Piped Into Yard/Plot",
    drinking_water_source == 13 ~ "Piped To Neighbor",
    drinking_water_source == 14 ~ "Public Tap/Standpipe",
    drinking_water_source == 21 ~ "Tube Well/Borehole",
    drinking_water_source == 31 ~ "Protected Dug Well",
    drinking_water_source == 32 ~ "Protected Spring",
    drinking_water_source == 41 ~ "Protected spring",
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
    drinking_water_source == 98 ~ NA_character_, # 98 set to NA to make it similar to other survey.
    TRUE ~ as.character(drinking_water_source)  
  ))


common_variables_df <- common_variables_df %>%
  mutate(drinking_water_location = case_when(
    drinking_water_location == 1 ~ "In Own Dwelling",
    drinking_water_location == 2 ~ "In Own Yard/Plot",
    drinking_water_location == 3 ~ "Elsewhere",
    TRUE ~ as.character(drinking_water_location)  
  ))

common_variables_df <- common_variables_df %>%
  mutate(cooking_at_hh_level = case_when(
    cooking_at_hh_level == 1 ~ "Yes",
    cooking_at_hh_level == 2 ~ "No",
    cooking_at_hh_level == 3 ~ "No appliances in the household",
    TRUE ~ as.character(cooking_at_hh_level)  
  ))

common_variables_df <- common_variables_df %>%
  mutate(landownership_legal_docs = case_when(
    landownership_legal_docs == 1 ~ "Yes",
    landownership_legal_docs == 2 ~ "No",
    landownership_legal_docs == 98 ~ "Don't know",
    landownership_legal_docs == 99 ~ "refuse to answer",
    TRUE ~ as.character(landownership_legal_docs)  
  ))


common_variables_df <- common_variables_df %>%
  mutate(electicity_or_light_source_most_used = case_when(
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
    TRUE ~ as.character(electicity_or_light_source_most_used)  #
  ))


common_variables_df <- common_variables_df %>%
  mutate(main_toilet_facility = case_when(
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
  ))


common_variables_df <- common_variables_df %>%
  mutate(hh_cooking_source = case_when(
    hh_cooking_source == 1 ~ "Solar cooker (thermal energy from the sun, not solar panels)",
    hh_cooking_source == 2 ~ "Electric stove",
    hh_cooking_source == 3 ~ "Piped natural gas stove",
    hh_cooking_source == 4 ~ "Biogas stove",
    hh_cooking_source == 5 ~ "Liquefied petroleum gas (LPG)/ cooking gas stove",
    hh_cooking_source == 6 ~ "Manufactured solid fuel stove",
    hh_cooking_source == 7 ~ "Traditional solid fuel stove (non-manufactured)",
    hh_cooking_source == 8 ~ "Liguid fuel stove",
    hh_cooking_source == 9 ~ "Moveable firepan",
    hh_cooking_source == 10 ~ "Three stone stove/open fire",
    hh_cooking_source == 11 ~ "Build stove with bricks and/or mud",
    hh_cooking_source == 96 ~ "Other, specify",
    TRUE ~ as.character(hh_cooking_source)  
  ))


common_variables_df <- common_variables_df %>%
  mutate(hh_cooking_fuel = case_when(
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
  ))

main_ssd_fds_subset = main_ssd %>% 
  select(Improved_dw, Improved_dw_final, electricity, shared_san_facility, Improved_san,
         crowding_cat,Clean_cookingfuel,time_to_access_water_min,number_of_hhmembers)


# Calculate proportion of missing values per column
missing_counts <- main_ssd_fds_subset %>%
  summarise_all(~sum(is.na(.))) %>%
  pivot_longer(everything(), names_to = "column", values_to = "count_missing") %>%
  mutate(prop = round(count_missing / nrow(main_ssd_fds_subset)*100,2)) %>% 
  filter(prop > 20)

# filter columns with high missing values.

main_ssd_fds_subset1 = cbind(main_ssd_fds_key_vars, common_variables_df, main_ssd_fds_subset)

cat('No. of selected variables: ', dim(main_ssd_fds_subset1 )[2])


#Land & House ownership - include depending on legal situation in country (do refugees have right to land ownership?)
#calculate agricultural land area (adjust to currencies used)
calculate_land <- function(land09, land21, land21a) {
  if (is.na(land09) || !grepl("B", land09)) {
    return(0)
  }
  if (is.na(land21a)) {
    land21a <- 0
  }
  if (land21a == 2) {
    return(land21)
  } else if (land21a == 1) {
    return(land21 * 0.42)
  } else if (land21a == 3) {
    return(land21 / 10000)
  }
  return(0)
}

main_ssd <- main_ssd %>%
  rowwise() %>%
  mutate(
    agricultural_land_ha = sum(
      calculate_land(Plot1_Land09, Plot1_Land21, Plot1_Land21a),
      calculate_land(Plot2_Land09, Plot2_Land21, Plot2_Land21a),
      calculate_land(Plot3_Land09, Plot3_Land21, Plot3_Land21a),
      calculate_land(Plot4_Land09, Plot4_Land21, Plot4_Land21a),
      na.rm = TRUE
    )
  ) %>%
  ungroup()%>%
  select(-starts_with("Plot"))

#recode 1/2 to 1/0 and impute NA values
###NAs in House ownership - assume that if household states they own the land that they live on, they also own the house
main_ssd <- main_ssd %>%
  mutate(House01 = ifelse(is.na(House01) & Land02 == 1, 1, House01))%>%
  mutate(across(
    c(Land01, House01),
    ~ ifelse(. == 1, 1, ifelse(. %in% c(98, 99), NA, 0)) %>% replace_na(0)
  ))

#Housing
##In South Sudan, if HH01 housing type 3 (traditional house such as tukul) or 4 (tent), the respondents were not asked about material of walls (HH02), roof (HH03) and floor (HH06) - this should be fixed in future FDS versions, but in case of high NA counts, worth double checking
###all obs HH01 = 3 (trad. house) we assume walls = mud bricks, roof = thatch, floor = earth/sand
###all obs HH01 = 4 (tent) we assume walls =no walls, roof=no roof, floor = earth/sand
main_ssd <- main_ssd %>%
  mutate(
    HH02 = ifelse(HH01 == 3 & is.na(HH02), 50, ifelse(HH01 == 4 & is.na(HH02), 11, HH02)),
    HH03 = ifelse(HH01 == 3 & is.na(HH03), 12, ifelse(HH01 == 4 & is.na(HH03), 11, HH03)),
    HH06 = ifelse(HH01 == 3 & is.na(HH06), 11, ifelse(HH01 == 4 & is.na(HH06), 11, HH06))
  )

#%%
main_ssd <- main_ssd %>%
  mutate(
    HH02_WI = case_when(
      HH02 %in% c(11, 12, 13) ~ "natural",
      HH02 %in% c(21, 22, 23, 24, 25, 26, 50) ~ "rudimentary",
      HH02 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
      TRUE ~ NA_character_
    ),
    HH03_WI = case_when(
      HH03 %in% c(11, 12, 13) ~ "natural",
      HH03 %in% c(21, 22, 23, 24) ~ "rudimentary",
      HH03 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
      TRUE ~ NA_character_
    ),
    HH06_WI = case_when(
      HH06 %in% c(11, 12) ~ "natural",
      HH06 %in% c(21, 22) ~ "rudimentary",
      HH06 %in% c(31, 32, 33, 34, 35, 36) ~ "finished",
      TRUE ~ NA_character_
    ),
    HH02_finished = case_when(HH02_WI == "finished" ~ 1, TRUE ~ 0),
    HH03_finished = case_when(HH03_WI == "finished" ~ 1, TRUE ~ 0),
    HH06_finished = case_when(HH06_WI == "finished" ~ 1, TRUE ~ 0), 
    HH02_rudimentary = case_when(HH02_WI == "rudimentary" ~ 1, TRUE ~ 0),
    HH03_rudimentary = case_when(HH03_WI == "rudimentary" ~ 1, TRUE ~ 0),
    HH06_rudimentary = case_when(HH06_WI == "rudimentary" ~ 1, TRUE ~ 0), 
    HH02_natural = case_when(HH02_WI == "natural" ~ 1, TRUE ~ 0),
    HH03_natural = case_when(HH03_WI == "natural" ~ 1, TRUE ~ 0),
    HH06_natural = case_when(HH06_WI == "natural" ~ 1, TRUE ~ 0)
  )


#Livestock ownership
##bin all livestock variables
main_ssd <- main_ssd %>%
  mutate(across(starts_with("Assets04"), ~ ifelse(is.na(.) | . == 99, 0, .))) %>%
  mutate(
    Assets04a_1 = ifelse(Assets04a >= 1 & Assets04a <= 4, 1, 0),
    Assets04a_2 = ifelse(Assets04a >= 5 & Assets04a <= 9, 1, 0),
    Assets04a_3 = ifelse(Assets04a >= 10 & Assets04a != 99, 1, 0),
    Assets04b_1 = ifelse(Assets04b >= 1 & Assets04b <= 4, 1, 0),
    Assets04b_2 = ifelse(Assets04b >= 5 & Assets04b <= 9, 1, 0),
    Assets04b_3 = ifelse(Assets04b >= 10 & Assets04b != 99, 1, 0),
    Assets04c_1 = ifelse(Assets04c >= 1 & Assets04c <= 4, 1, 0),
    Assets04c_2 = ifelse(Assets04c >= 5 & Assets04c <= 9, 1, 0),
    Assets04c_3 = ifelse(Assets04c >= 10 & Assets04c != 99, 1, 0),
    Assets04d_1 = ifelse(Assets04d >= 1 & Assets04d <= 4, 1, 0),
    Assets04d_2 = ifelse(Assets04d >= 5 & Assets04d <= 9, 1, 0),
    Assets04d_3 = ifelse(Assets04d >= 10 & Assets04d != 99, 1, 0),
    Assets04e_1 = ifelse(Assets04e >= 1 & Assets04e <= 4, 1, 0),
    Assets04e_2 = ifelse(Assets04e >= 5 & Assets04e <= 9, 1, 0),
    Assets04e_3 = ifelse(Assets04e >= 10 & Assets04e != 99, 1, 0),
    Assets04f_1 = ifelse(Assets04f >= 1 & Assets04f <= 4, 1, 0),
    Assets04f_2 = ifelse(Assets04f >= 5 & Assets04f <= 9, 1, 0),
    Assets04f_3 = ifelse(Assets04f >= 10 & Assets04f != 99, 1, 0),
    Assets04g_1 = ifelse(Assets04g >= 1 & Assets04g <= 4, 1, 0),
    Assets04g_2 = ifelse(Assets04g >= 5 & Assets04g <= 9, 1, 0),
    Assets04g_3 = ifelse(Assets04g >= 10 & Assets04g != 99, 1, 0)
  )%>%
  select(-c(Assets04a, Assets04b, Assets04c, Assets04d, Assets04e, Assets04f, Assets04g, Assets03))


#recode all other asset variables and bank account access into 0/1
main_ssd <- main_ssd %>%
  mutate(across(
    c(HH_30a, starts_with("Assets01"), starts_with("Assets02")),
    ~ ifelse(. == 1, 1, ifelse(. %in% c(98, 99), NA, 0)) %>% replace_na(0)
  ))

#create population groups of interest (in SSD: refugees in the south, refugees in the north and host community in the north)
main_ssd1 <- main_ssd %>%

  mutate(
    group = case_when(
      Intro_07_1 == 1 & Region == "South" ~ "Refugees South",
      Intro_07_1 == 1 & Region == "North" ~ "Refugees North",
      Intro_07_1 == 3 & Region == "North" ~ "Host Community North",
      TRUE ~ NA_character_  # exclude others if needed
    )
  )

# #save main_ssd
# write.csv(main_ssd1, "survey_data/main_ssd.csv", row.names = FALSE)
