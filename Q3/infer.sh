# This script should run the inference

#!/bin/bash

# LABEL_TEMPLATES = {
#     "/location/location/contains":                        "LOCATION:{s} is a location containing {o}",
#     "/people/person/nationality":                         "PEOPLE:{s} is a person with nationality {o}",
#     "/location/country/capital":                          "LOCATION:{s} is a nation with capital {o}",
#     "/people/person/place_lived":                         "PEOPLE:{s} is a person who lived in {o}",
#     "/location/administrative_division/country":          "LOCATION:{s} is a location contained in country {o}",
#     "/location/country/administrative_divisions":         "LOCATION:{s} is a nation containing {o}",
#     "/location/neighborhood/neighborhood_of":             "LOCATION:{s} is a neighborhood in {o}",
#     "/people/person/place_of_birth":                      "PEOPLE:{s} is a person who was born in {o}",
#     "/people/deceased_person/place_of_death":             "PEOPLE:{s} is a person who died in {o}",
#     "/people/person/children":                            "PEOPLE:{s} is a person with child {o}",
#     "/business/person/company":                           "BUSINESS:{s} is a person working at {o}",
#     "/business/company/place_founded":                    "BUSINESS:{s} is a company founded in {o}",
#     "/business/company_shareholder/major_shareholder_of": "BUSINESS:{s} is an investor in {o}",
#     "/business/company/major_shareholders":               "BUSINESS:{s} is a company with investor {o}",
#     "/sports/sports_team_location/teams":                 "SPORTS:{s} is a location hosting team {o}",
#     "/sports/sports_team/location":                       "SPORTS:{s} is a team playing in {o}",
#     "/people/person/religion":                            "PEOPLE:{s} is a person with religion {o}",
#     "/people/ethnicity/geographic_distribution":          "PEOPLE:{s} is an ethnicity found in {o}",
#     "/business/company/founders":                         "BUSINESS:{s} is a company founded by {o}",
#     "/business/company/advisors":                         "BUSINESS:{s} is a company with advisor {o}",
#     "/business/company/industry":                         "BUSINESS:{s} is a company in industry {o}",
#     "/people/person/ethnicity":                           "PEOPLE:{s} is a person with ethnicity {o}",
#     "/people/ethnicity/people":                           "PEOPLE:{s} is an ethnicity of person {o}",
#     "/people/person/profession":                          "PEOPLE:{s} is a person with profession {o}",
    
# }


lang=$1
test_file_path=$2
OUTPUT_DIR=$3

python infer.py --lang $lang --test_path $test_file_path --output_dir $OUTPUT_DIR