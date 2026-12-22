# Importing the libraries.
import streamlit as st
import pandas as pd
import plotly.express as px

# Creating the application.
st.set_page_config(
    page_title="COVID-19 Country Dashboard",
    layout="wide"
)

st.title("COVID-19 Country Dashboard")

st.write(
    "Explore and compare historical COVID-19 cases and deaths "
    "across countries using Johns Hopkins University CSSE data."
)

st.caption("Historical data: JHU ended reporting in March 2023.")

# Importing and cleaning the COVID-19 data.
@st.cache_data
def load_covid(data_type):

    url = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
        "time_series_covid19_" + data_type + "_global.csv"
    )

    covid_df = pd.read_csv(url)

    # Identifying the date columns.
    date_columns = list(covid_df.columns[4:])

    # Selecting the country and date columns.
    covid_df = covid_df[["Country/Region"] + date_columns].copy()

    # Renaming the country column.
    covid_df = covid_df.rename(
        columns={"Country/Region": "Country"}
    )

    # Converting reported counts to numeric values.
    for column in date_columns:
        covid_df[column] = pd.to_numeric(
            covid_df[column], errors="coerce"
        )

    # Aggregating province and state counts by country.
    country_df = covid_df.groupby(
        "Country", as_index=False
    )[date_columns].sum(min_count=1)

    # Reshaping the data from wide to long format.
    covid_long_df = country_df.melt(
        id_vars="Country",
        var_name="Date",
        value_name="Cumulative"
    )

    # Converting dates to datetime format.
    covid_long_df["Date"] = pd.to_datetime(
        covid_long_df["Date"], format="%m/%d/%y"
    )

    # Sorting the data by country and date.
    covid_long_df = covid_long_df.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    # Calculating daily counts from cumulative counts.
    covid_long_df["Daily"] = covid_long_df.groupby(
        "Country"
    )["Cumulative"].diff()

    return covid_long_df

# Creating the sidebar.
st.sidebar.header("Dashboard Controls")

# Selecting confirmed cases or deaths.
indicator = st.sidebar.radio(
    "COVID-19 Information",
    ["Confirmed Cases", "Deaths"]
)

if indicator == "Confirmed Cases":
    data_type = "confirmed"
else:
    data_type = "deaths"

# Loading the selected dataset.
try:
    covid_long_df = load_covid(data_type)
except Exception as error:
    st.error(f"Unable to retrieve the dataset: {error}")
    st.stop()

# Selecting one or more countries.
countries = sorted(covid_long_df["Country"].unique())

selected_countries = st.sidebar.multiselect(
    "Select Countries",
    countries,
    default=["US"]
)

# Selecting daily or cumulative counts.
count_type = st.sidebar.radio(
    "Display Counts As",
    ["Daily", "Cumulative"]
)

# Identifying the available date range.
first_date = covid_long_df["Date"].min().date()
last_date = covid_long_df["Date"].max().date()

# Allowing the user to select a date range.
date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(first_date, last_date),
    min_value=first_date,
    max_value=last_date
)

# Checking the user selections.
if not selected_countries:
    st.warning("Please select at least one country.")
    st.stop()

if len(date_range) != 2:
    st.warning("Please select a start and end date.")
    st.stop()

# Filtering the data.
selected_df = covid_long_df[
    covid_long_df["Country"].isin(selected_countries)
    & (covid_long_df["Date"] >= pd.Timestamp(date_range[0]))
    & (covid_long_df["Date"] <= pd.Timestamp(date_range[1]))
].copy()

# Creating the interactive line plot.
fig = px.line(
    selected_df,
    x="Date",
    y=count_type,
    color="Country",
    title=f"{count_type} COVID-19 {indicator} by Country",
    labels={
        "Date": "Reporting Date",
        count_type: f"{count_type} {indicator}"
    }
)

# Displaying the interactive plot.
st.plotly_chart(fig)

# Displaying the corresponding data.
st.subheader("Selected Data")

st.dataframe(
    selected_df[["Country", "Date", count_type]]
)

# Providing information about the data.
st.caption(
    f"Available reporting dates: {first_date} to {last_date}"
)

st.write(
    "Daily counts are calculated by subtracting the previous "
    "day's cumulative count. Negative daily values may reflect "
    "reporting corrections. The first daily observation is missing "
    "because there is no previous observation."
)

# Providing the original data source.
st.markdown(
    "[Data Source: Johns Hopkins University CSSE COVID-19 Repository]"
    "(https://github.com/CSSEGISandData/COVID-19/tree/master/"
    "csse_covid_19_data/csse_covid_19_time_series)"
)