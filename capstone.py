# Global COVID-19 Surveillance Dashboard
# Kenneth Brown - Capstone Project

# PART 1 - Importing libraries and configuring the application.

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Global COVID-19 Surveillance Dashboard",
    layout="wide"
)

st.title("Global COVID-19 Surveillance Dashboard")

st.write(
    "Historical COVID-19 reporting data from Johns Hopkins University CSSE."
)

# Identifying reporting groups that are not countries or territories.

NON_COUNTRY_LOCATIONS = [
    "Antarctica",
    "Diamond Princess",
    "MS Zaandam",
    "Summer Olympics 2020",
    "Winter Olympics 2022"
]


# PART 2 - Importing the raw datasets.

@st.cache_data
def load_raw_data():

    base_url = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
    )

    confirmed_df = pd.read_csv(
        base_url + "time_series_covid19_confirmed_global.csv"
    )

    deaths_df = pd.read_csv(
        base_url + "time_series_covid19_deaths_global.csv"
    )

    return confirmed_df, deaths_df


# PART 3 - Investigating the original datasets.

def investigate_data(df):

    date_columns = df.columns[4:]
    raw_counts = df[date_columns]

    numeric_counts = raw_counts.apply(
        pd.to_numeric, errors="coerce"
    )

    dates = pd.to_datetime(
        date_columns,
        format="%m/%d/%y",
        errors="coerce"
    )

    valid_dates = dates.dropna()

    expected_dates = pd.date_range(
        valid_dates.min(),
        valid_dates.max(),
        freq="D"
    )

    results = {
        "Original rows": df.shape[0],
        "Original columns": df.shape[1],
        "Unique reporting groups": df["Country/Region"].nunique(),
        "First reporting date": valid_dates.min().date(),
        "Last reporting date": valid_dates.max().date(),
        "Missing country names": df["Country/Region"].isna().sum(),
        "Missing province/state names": df["Province/State"].isna().sum(),

        "Non-country reporting records":
            df["Country/Region"].isin(NON_COUNTRY_LOCATIONS).sum(),

        "Exact duplicate records": df.duplicated().sum(),

        "Duplicate geographic identifiers":
            df.duplicated(
                subset=["Country/Region", "Province/State"]
            ).sum(),

        "Missing reported counts":
            raw_counts.isna().sum().sum(),

        "Non-numeric reported counts":
            (raw_counts.notna() & numeric_counts.isna()).sum().sum(),

        "Invalid date headers":
            dates.isna().sum(),

        "Missing reporting dates":
            len(expected_dates.difference(valid_dates)),

        "Negative cumulative counts":
            numeric_counts.lt(0).sum().sum(),

        "Decreases in cumulative counts":
            numeric_counts.diff(axis=1).lt(0).sum().sum()
    }

    return results


# PART 4 - Cleaning, aggregating and reshaping the datasets.

def clean_data(df, measure):

    # Removing duplicate records and missing country identifiers.

    df = df.drop_duplicates().copy()

    df["Country/Region"] = df["Country/Region"].str.strip()

    df = df[
        df["Country/Region"].notna()
        & df["Country/Region"].ne("")
    ].copy()

    # Removing non-country reporting groups.

    df = df[
        ~df["Country/Region"].isin(NON_COUNTRY_LOCATIONS)
    ].copy()

    # Validating geographic identifiers.

    if df.duplicated(
        subset=["Country/Region", "Province/State"]
    ).any():

        raise ValueError(
            "Duplicate geographic identifiers require investigation."
        )

    # Validating reporting dates.

    date_columns = list(df.columns[4:])

    dates = pd.to_datetime(
        date_columns,
        format="%m/%d/%y"
    )

    expected_dates = pd.date_range(
        dates.min(),
        dates.max(),
        freq="D"
    )

    if not dates.is_unique or len(expected_dates.difference(dates)) > 0:

        raise ValueError(
            "Reporting dates contain duplicates or gaps."
        )

    # Converting reported counts to numeric data.

    df[date_columns] = df[date_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Treating invalid negative cumulative counts as missing.

    df[date_columns] = df[date_columns].mask(
        df[date_columns] < 0
    )

    # Aggregating province/state observations by country.

    grouped = df.groupby("Country/Region")

    country_df = grouped[date_columns].sum(min_count=1)

    # Identifying incomplete country totals.

    valid_counts = grouped[date_columns].count()

    expected_counts = grouped.size()

    country_df = country_df.where(
        valid_counts.eq(expected_counts, axis=0)
    )

    country_df = country_df.copy().reset_index()

    country_df = country_df.rename(
        columns={"Country/Region": "Country"}
    )

    # Reshaping the dataset from wide format to long format.

    long_df = country_df.melt(
        id_vars="Country",
        var_name="Date",
        value_name=measure
    )

    long_df["Date"] = pd.to_datetime(
        long_df["Date"],
        format="%m/%d/%y"
    )

    return long_df


# PART 5 - Merging the datasets and calculating daily counts.

@st.cache_data
def prepare_data():

    raw_confirmed, raw_deaths = load_raw_data()

    # Investigating the original data before cleaning.

    audit_df = pd.DataFrame({
        "Confirmed Cases": investigate_data(raw_confirmed),
        "Deaths": investigate_data(raw_deaths)
    })

    confirmed = clean_data(
        raw_confirmed,
        "Cumulative Cases"
    )

    deaths = clean_data(
        raw_deaths,
        "Cumulative Deaths"
    )

    # Merging the datasets by country and reporting date.

    covid_df = confirmed.merge(
        deaths,
        on=["Country", "Date"],
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    merge_results = covid_df["_merge"].value_counts()

    covid_df = covid_df.drop(columns="_merge")

    covid_df = covid_df.sort_values(
        ["Country", "Date"]
    ).reset_index(drop=True)

    # Calculating daily changes before applying date filters.

    for measure in ["Cases", "Deaths"]:

        covid_df["Daily " + measure] = covid_df.groupby(
            "Country"
        )["Cumulative " + measure].diff()

    return (
        covid_df,
        audit_df,
        merge_results,
        raw_confirmed,
        raw_deaths
    )


# PART 6 - Calculating trends by reporting interval.

def aggregate_trends(df, measure, interval):

    df = df.sort_values(["Country", "Date"]).copy()

    # Weekly reporting blocks begin on the first selected date.

    if interval == "Weekly":

        first_day = df["Date"].min()

        week_number = (df["Date"] - first_day).dt.days // 7

        df["Period start"] = first_day + pd.to_timedelta(
            week_number * 7,
            unit="D"
        )

    else:

        # Daily uses individual dates.
        # Monthly and annual use calendar months.

        frequency = "D" if interval == "Daily" else "M"

        df["Period start"] = df["Date"].dt.to_period(
            frequency
        ).dt.start_time

    daily = "Daily " + measure

    grouped = df.groupby(["Country", "Period start"])

    # Recording the dates included within each reporting period.

    trend_df = grouped["Date"].agg(["min", "max", "size"]).rename(
        columns={
            "min": "Selected start",
            "max": "Selected end",
            "size": "Selected days"
        }
    )

    # Computing one mean and total for each reporting period.

    trend_df["Observed days"] = grouped[daily].count()

    trend_df["Average daily reports"] = grouped[daily].mean()

    trend_df["Net reported counts"] = grouped[daily].sum(min_count=1)

    trend_df = trend_df.reset_index()

    if interval == "Weekly":

        trend_df["Period end"] = (
            trend_df["Period start"] + pd.Timedelta(days=6)
        )

    else:

        trend_df["Period end"] = trend_df["Period start"].dt.to_period(
            frequency
        ).dt.end_time.dt.normalize()

    # Comparing observed days with the full period length.

    trend_df["Calendar days"] = (
        trend_df["Period end"] - trend_df["Period start"]
    ).dt.days + 1

    trend_df["Coverage"] = "Complete"

    trend_df.loc[
        trend_df["Observed days"] < trend_df["Calendar days"],
        "Coverage"
    ] = "Partial"

    return trend_df.sort_values(
        ["Country", "Period start"]
    ).reset_index(drop=True)


# PART 7 - Creating reusable visualization and data export functions.

def display_overview_chart(df, measure, count_type, chart_key):

    column = count_type + " " + measure

    plot_df = df[
        ["Country", "Date", column]
    ].copy()

    if not plot_df[column].notna().any():

        st.info("No observations are available.")

        return

    # Creating an interactive time-series graph.

    fig = px.line(
        plot_df,
        x="Date",
        y=column,
        color="Country",
        title=f"{count_type} reported {measure.lower()}".title(),
        markers=plot_df["Date"].nunique() <= 60,
        labels={
            "Date": "Reporting date",
            column: "Reported " + measure.lower()
        }
    )

    fig.update_traces(connectgaps=False)

    fig.update_layout(
        hovermode="x unified",
        height=420,
        legend_title_text="Country / region"
    )

    st.plotly_chart(
        fig,
        key=chart_key
    )


# Creating a function for displaying and downloading data.

def display_data(data, file_name):

    with st.expander("View underlying data"):

        st.dataframe(
            data,
            hide_index=True
        )

    st.download_button(
        "Download data (CSV)",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        key=file_name,
        help="Download the underlying numerical data for this tab as a CSV file.",
        on_click="ignore"
    )


# PART 8 - Loading the data and creating shared dashboard filters.

try:

    covid_df, audit_df, merge_results, raw_confirmed, raw_deaths = prepare_data()

except Exception as error:

    st.error(f"Data preparation error: {error}")

    st.stop()


first_date = covid_df["Date"].min().date()

last_date = covid_df["Date"].max().date()

st.sidebar.header("Dashboard Filters")

selected_countries = st.sidebar.multiselect(
    "Select countries or regions",
    sorted(covid_df["Country"].unique()),
    default=["US"],
    key="country_selection",
    help="Country selection applies to all dashboard graphs and summaries."
)

dashboard_start = st.sidebar.date_input(
    "Start Date",
    value=first_date,
    min_value=first_date,
    max_value=last_date,
    key="dashboard_start",
    help="First reporting date included in dashboard statistics and overview graphs."
)

dashboard_end = st.sidebar.date_input(
    "End Date",
    value=last_date,
    min_value=first_date,
    max_value=last_date,
    key="dashboard_end",
    help="Last reporting date included. Cumulative totals include all earlier "
         "reports through this date."
)

st.sidebar.caption(
    "Trend Analysis can override the dashboard date range."
)

# Retaining all dates for the countries selected.

country_df = covid_df[
    covid_df["Country"].isin(selected_countries)
].copy()

# Applying the dashboard date range to the overview and quality measures.

overview_df = country_df[
    country_df["Date"].between(
        pd.Timestamp(dashboard_start),
        pd.Timestamp(dashboard_end)
    )
].copy()

st.caption(f"Historical Archive: {first_date} to {last_date}")

overview_tab, trends_tab, quality_tab = st.tabs(
    [
        "COVID-19 Overview",
        "Trend Analysis",
        "Data Quality & Methodology"
    ]
)


# PART 9 - COVID-19 Overview.

with overview_tab:

    st.subheader("Reported COVID-19 Burden")

    if dashboard_start > dashboard_end:

        st.error("Dashboard start date must be on or before the end date.")

    elif not selected_countries:

        st.info("Select at least one country or region.")

    else:

        st.caption(
            f"Dashboard Reporting Period: {dashboard_start} to {dashboard_end}"
        )

        # Summarizing the selected dates for each country.

        summary = []

        for country, group in overview_df.groupby("Country"):

            row = {"Country": country}

            for measure in ["Cases", "Deaths"]:

                daily = group["Daily " + measure]

                endpoint = group.loc[
                    group["Date"] == pd.Timestamp(dashboard_end),
                    "Cumulative " + measure
                ]

                row["Net " + measure + " in Period"] = daily.sum(min_count=1)

                row["Cumulative " + measure + " at End"] = (
                    endpoint.iloc[0] if not endpoint.empty else None
                )

                row["Peak Daily " + measure] = daily.max()

                row[measure + " Peak Date"] = (
                    group.loc[daily.idxmax(), "Date"].date()
                    if daily.notna().any() else None
                )

            summary.append(row)

        summary_df = pd.DataFrame(summary)

        # Summing country-level results for selected countries.

        net_cases = summary_df["Net Cases in Period"].sum(
            min_count=len(selected_countries)
        )

        net_deaths = summary_df["Net Deaths in Period"].sum(
            min_count=len(selected_countries)
        )

        cumulative_cases = summary_df["Cumulative Cases at End"].sum(
            min_count=len(selected_countries)
        )

        cumulative_deaths = summary_df["Cumulative Deaths at End"].sum(
            min_count=len(selected_countries)
        )

        m1, m2 = st.columns(2)

        m1.metric(
            "Net Reported Cases In Period",
            f"{net_cases:,.0f}" if pd.notna(net_cases) else "N/A",
            help="Sum of available daily case reporting changes in the dashboard "
                 "date range, including any retrospective corrections."
        )

        m2.metric(
            "Net Reported Deaths In Period",
            f"{net_deaths:,.0f}" if pd.notna(net_deaths) else "N/A",
            help="Sum of available daily death reporting changes in the dashboard "
                 "date range, including any retrospective corrections."
        )

        m3, m4 = st.columns(2)

        m3.metric(
            "Cumulative Reported Cases At End",
            f"{cumulative_cases:,.0f}" if pd.notna(cumulative_cases) else "N/A",
            help="Sum of cumulative case counts on the selected dashboard end "
                 "date. Includes reports before the selected start date."
        )

        m4.metric(
            "Cumulative Reported Deaths At End",
            f"{cumulative_deaths:,.0f}" if pd.notna(cumulative_deaths) else "N/A",
            help="Sum of cumulative death counts on the selected dashboard end "
                 "date. Includes reports before the selected start date."
        )

        st.subheader("Country Summary")

        st.dataframe(
            summary_df,
            hide_index=True
        )

        if overview_df[["Daily Cases", "Daily Deaths"]].isna().any().any():

            st.info(
                "Unavailable daily changes are excluded from the period totals. "
                "The first archive date has no preceding observation."
            )

        # Independent controls for the cases and deaths graphs.

        cases_type = st.radio(
            "Case Count Type",
            ["Daily", "Cumulative"],
            horizontal=True,
            key="overview_cases_type",
            help="Daily: change from the preceding cumulative case count. "
                 "Cumulative: total reported cases to date. "
                 "This changes only the cases graph."
        )

        display_overview_chart(
            overview_df,
            "Cases",
            cases_type,
            "overview_cases_chart"
        )

        deaths_type = st.radio(
            "Death Count Type",
            ["Daily", "Cumulative"],
            horizontal=True,
            key="overview_deaths_type",
            help="Daily: change from the preceding cumulative death count. "
                 "Cumulative: total reported deaths to date. "
                 "This changes only the deaths graph."
        )

        display_overview_chart(
            overview_df,
            "Deaths",
            deaths_type,
            "overview_deaths_chart"
        )

        st.caption(
            "Both graphs reflect the dashboard date range. Cumulative counts "
            "are not reset to zero at the start date. Daily counts are net "
            "reporting changes rather than reports by disease onset date."
        )

        display_data(
            overview_df,
            "covid_overview.csv"
        )


# PART 10 - Trend Analysis.

with trends_tab:

    control1, control2 = st.columns(2)

    trend_measure = control1.radio(
        "Measure",
        ["Cases", "Deaths"],
        horizontal=True,
        key="trend_measure",
        help="Choose the measure displayed on the trend graph. "
             "This does not change the overview graphs."
    )

    interval = control2.selectbox(
        "Reporting Interval",
        ["Daily", "Weekly", "Monthly", "Annual"],
        index=2,
        key="trend_interval",
        help="Daily: actual daily change. "
             "Weekly: average daily reports in each seven-day block "
             "starting from the first selected date. "
             "Monthly: average daily reports in each calendar month. "
             "Annual: monthly averages within the selected calendar year."
    )

    # Annual trends use a year from the full archive.

    if interval == "Annual":

        years = sorted(covid_df["Date"].dt.year.unique().tolist())

        year = st.selectbox(
            "Select Year",
            years,
            index=years.index(2022) if 2022 in years else len(years) - 1,
            key="trend_year",
            help="Displays monthly averages within this calendar year. "
                 "The year overrides the dashboard date range. "
                 "2020 and 2023 have partial archive coverage."
        )

        trend_start = max(
            pd.Timestamp(year=year, month=1, day=1).date(),
            first_date
        )

        trend_end = min(
            pd.Timestamp(year=year, month=12, day=31).date(),
            last_date
        )

        st.caption(
            "Annual selection overrides the dashboard date range."
        )

    else:

        # Allowing the trend graph to retain or override the dashboard dates.

        date_source = st.radio(
            "Trend Date Range",
            ["Use Dashboard Dates", "Custom Date Range"],
            horizontal=True,
            key="trend_date_source",
            help="Dashboard dates follow the sidebar. Custom dates override "
                 "the sidebar for the trend graph only."
        )

        if date_source == "Custom Date Range":

            date1, date2 = st.columns(2)

            trend_start = date1.date_input(
                "Trend Start Date",
                value=first_date,
                min_value=first_date,
                max_value=last_date,
                key="trend_start_date",
                help="First date for the trend graph, independent of dashboard dates."
            )

            trend_end = date2.date_input(
                "Trend End Date",
                value=last_date,
                min_value=first_date,
                max_value=last_date,
                key="trend_end_date",
                help="Last date for the trend graph. Partial weeks and months "
                     "use only the observations within your selected dates."
            )

        else:

            trend_start = dashboard_start

            trend_end = dashboard_end

    st.caption(
        f"Trend Reporting Period: {trend_start} to {trend_end}"
    )

    if trend_start > trend_end:

        st.error("Trend start date must be on or before the end date.")

    elif not selected_countries:

        st.info("Select at least one country or region.")

    else:

        # Using full country histories so trend overrides are not limited
        # by the overview filter.

        selected_df = country_df[
            country_df["Date"].between(
                pd.Timestamp(trend_start),
                pd.Timestamp(trend_end)
            )
        ].copy()

        trend_df = aggregate_trends(
            selected_df,
            trend_measure,
            interval
        )

        # Labelling the statistic represented by each plotted point.

        x_column = "Period start"

        if interval == "Daily":

            title = f"Daily Reported {trend_measure}"

            label = f"Daily Reported {trend_measure}"

            x_label = "Reporting Date"

        elif interval == "Weekly":

            title = f"Weekly Average Daily Reported {trend_measure}"

            label = f"Average Daily Reported {trend_measure}"

            x_column = "Selected end"

            x_label = "Reporting Week End"

        elif interval == "Monthly":

            title = f"Monthly Average Daily Reported {trend_measure}"

            label = f"Average Daily Reported {trend_measure}"

            x_label = "Calendar Month"

        else:

            title = f"Monthly Average Daily Reported {trend_measure} In {year}"

            label = f"Average Daily Reported {trend_measure}"

            x_label = "Calendar Month"

        if trend_df["Average daily reports"].notna().any():

            # Creating concise hover labels for each reporting interval.

            if interval == "Daily":

                trend_df["Hover Period"] = trend_df["Period start"].dt.strftime(
                    "%b %d, %Y"
                )

            elif interval == "Weekly":

                trend_df["Hover Period"] = (
                    trend_df["Selected start"].dt.strftime("%b %d, %Y")
                    + " to "
                    + trend_df["Selected end"].dt.strftime("%b %d, %Y")
                )

            else:

                trend_df["Hover Period"] = trend_df["Period start"].dt.strftime(
                    "%b %Y"
                )

            # Creating the interactive trend graph.

            fig = px.line(
                trend_df,
                x=x_column,
                y="Average daily reports",
                color="Country",
                markers=interval != "Daily" or trend_df["Period start"].nunique() <= 60,
                title=title.title(),
                labels={
                    x_column: x_label,
                    "Average daily reports": label
                },
                custom_data=[
                    "Hover Period",
                    "Net reported counts"
                ]
            )

            # Displaying only the relevant information when hovering.

            if interval == "Daily":

                fig.update_traces(
                    hovertemplate=(
                        "%{fullData.name}<br>"
                        "%{customdata[0]}<br>"
                        "Count: %{y:,.0f}"
                        "<extra></extra>"
                    )
                )

            else:

                fig.update_traces(
                    hovertemplate=(
                        "%{fullData.name}<br>"
                        "%{customdata[0]}<br>"
                        "Average: %{y:,.2f}<br>"
                        "Count (Net): %{customdata[1]:,.0f}"
                        "<extra></extra>"
                    )
                )

            # Open markers identify periods with incomplete daily observations.

            for trace in fig.data:

                rows = trend_df[
                    trend_df["Country"] == trace.name
                ]

                trace.marker.symbol = [
                    "circle" if item == "Complete" else "circle-open"
                    for item in rows["Coverage"]
                ]

                trace.marker.size = 8

                trace.connectgaps = False

            # Displaying appropriate date labels for each reporting interval.

            if interval == "Weekly":

                week_ends = sorted(trend_df["Selected end"].unique())

                tick_step = max(
                    1,
                    (len(week_ends) + 11) // 12
                )

                fig.update_xaxes(
                    tickmode="array",
                    tickvals=week_ends[::tick_step],
                    tickformat="%b %d, %Y",
                    tickangle=-30
                )

            elif interval in ["Monthly", "Annual"]:

                fig.update_xaxes(
                    tickformat="%b %Y"
                )

            fig.update_layout(
                hovermode="closest",
                height=500,
                legend_title_text="Country / Region"
            )

            st.plotly_chart(
                fig,
                key="trend_chart"
            )

        else:

            st.info(
                "No valid daily changes are available in this period."
            )

        st.caption(
            "Daily changes are calculated before filtering. Weekly means use "
            "successive seven-day blocks beginning at the selected start date; "
            "the last incomplete block is plotted on its actual last selected date. "
            "Monthly means use calendar months."
        )

        if trend_df["Coverage"].eq("Partial").any():

            st.info(
                "Partial periods contain fewer valid daily observations than the "
                "full calendar period. Open markers identify partial weeks or months. "
                "See the underlying data table for selected dates and observed days. "
                "Missing observations are not estimated."
            )

        display_data(
            trend_df.drop(columns=["Hover Period"], errors="ignore"),
            "covid_trends.csv"
        )


# PART 11 - Data Quality & Methodology.

with quality_tab:

    st.subheader("Filtered Data Quality")

    st.caption(
        f"Dashboard Reporting Period: {dashboard_start} to {dashboard_end}. "
        "The following measures use the dashboard filters."
    )

    if dashboard_start > dashboard_end:

        st.error("Dashboard start date must be on or before the end date.")

    elif not selected_countries:

        st.info("Select at least one country or region.")

    else:

        m1, m2 = st.columns(2)

        m1.metric(
            "Selected Reporting Groups",
            overview_df["Country"].nunique()
        )

        m2.metric(
            "Selected Country-Date Observations",
            f"{len(overview_df):,}"
        )

        quality_summary = pd.DataFrame({

            "Measure": ["Cases", "Deaths"],

            "Missing Cumulative Counts": [
                overview_df["Cumulative Cases"].isna().sum(),
                overview_df["Cumulative Deaths"].isna().sum()
            ],

            "Unavailable Daily Changes": [
                overview_df["Daily Cases"].isna().sum(),
                overview_df["Daily Deaths"].isna().sum()
            ],

            "Negative Daily Changes": [
                overview_df["Daily Cases"].lt(0).sum(),
                overview_df["Daily Deaths"].lt(0).sum()
            ]

        })

        st.dataframe(
            quality_summary,
            hide_index=True
        )

    st.subheader("Exploratory Data Analysis")

    st.write(
        "The source-data assessment below describes the complete original "
        "CSV archives before cleaning, regardless of dashboard selection."
    )

    st.dataframe(audit_df.astype(str))

    st.subheader("Data Cleaning And Transformation")

    st.markdown("""
- Removed exact duplicates and missing country identifiers when present.
- Excluded five non-country reporting groups.
- Validated geographic identifiers and reporting dates.
- Converted counts to numeric data and retained invalid values as missing.
- Aggregated province/state records by country.
- Reshaped the two datasets from wide to long format.
- Merged cases and deaths by country and reporting date.
- Preserved negative daily reporting changes and unavailable observations.
""")

    st.subheader("Full Archive Merge Validation")

    st.dataframe(
        merge_results.rename("Number of records").to_frame()
    )

    m1, m2 = st.columns(2)

    m1.metric(
        "Retained Reporting Groups",
        covid_df["Country"].nunique()
    )

    m2.metric(
        "Prepared Country-Date Observations",
        f"{len(covid_df):,}"
    )

    st.subheader("Calculation Methodology")

    st.markdown("""
- **Cumulative burden:** Reported cumulative count through the selected dashboard end date.
- **Daily count:** Current cumulative count minus the preceding day's cumulative count.
- **Net period counts:** Sum of available daily reporting changes within the selected period.
- **Weekly trend:** One mean of valid daily changes per consecutive seven-day block, beginning on the selected start date. The first complete block ends six days after the start date.
- **Monthly trend:** Mean of valid daily changes within each selected calendar month.
- **Annual view:** Monthly means within the selected calendar year.
- **Partial period:** Valid daily changes cover fewer days than the full calendar period.
""")

    st.write(
        "The first archive date has no preceding observation, so its daily "
        "change is unavailable. Negative daily changes may reflect reporting "
        "corrections. Missing province names can indicate national reporting."
    )

    with st.expander("Examine Original Datasets"):

        st.write("Confirmed Cases: Raw Data Preview")

        st.dataframe(
            raw_confirmed.iloc[:5, :10]
        )

        st.write("Deaths: Raw Data Preview")

        st.dataframe(
            raw_deaths.iloc[:5, :10]
        )


# PART 12 - Source and limitations.

st.divider()

st.caption(
    "Historical surveillance data only. JHU discontinued reporting in March 2023. "
    "Counts are not population-adjusted and reflect differences in testing "
    "and reporting practices."
)

st.markdown(
    "[Johns Hopkins University CSSE COVID-19 Data Repository]"
    "(https://github.com/CSSEGISandData/COVID-19/tree/master/"
    "csse_covid_19_data/csse_covid_19_time_series)"
)
