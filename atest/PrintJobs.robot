*** Settings ***
Library    DocTest.VisualTest    take_screenshots=True        DPI=72
Library    DocTest.PrintJobTests
Library    OperatingSystem


*** Variables ***
${TESTDATA_DIR}    testdata
${MASK_DIR}    testdata
${PJ_DIR}    ${CURDIR}/../utest/testdata/printjobs

*** Test Cases ***
Visually Compare Two PCL Invoices with missing Logo
    Run Keyword And Expect Error    The compared images are different.    Compare Images    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_no_logo.pcl

Visually Compare Two PCL Invoices with missing Logo and mask
    Compare Images    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_no_logo.pcl    placeholder_file=${MASK_DIR}/mask_logo.json    threshold=0.00004

Visually Compare Two PS Invoices with missing Logo
    Run Keyword And Expect Error    The compared images are different.    Compare Images    ${TESTDATA_DIR}/invoice.ps    ${TESTDATA_DIR}/invoice_no_logo.ps

Visually Compare Two PS Invoices with missing Logo and mask
    Compare Images    ${TESTDATA_DIR}/invoice.ps    ${TESTDATA_DIR}/invoice_no_logo.ps    placeholder_file=${MASK_DIR}/mask_logo.json    threshold=0.00004

Compare content of two PCL Print Jobs with same metadata
    Compare Print Jobs    pcl    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_no_logo.pcl

Compare content of two PCL Print Jobs from URL with same metadata
    Compare Print Jobs    pcl    https://github.com/manykarim/robotframework-doctestlibrary/raw/main/testdata/invoice.pcl    https://github.com/manykarim/robotframework-doctestlibrary/raw/main/testdata/invoice_no_logo.pcl

Compare content of two PCL Print Jobs with diff metadata
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_letterformat.pcl

Compare content of two PCL Print Jobs from URL with diff metadata
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    https://github.com/manykarim/robotframework-doctestlibrary/raw/main/testdata/invoice.pcl    https://github.com/manykarim/robotframework-doctestlibrary/raw/main/testdata/invoice_letterformat.pcl


Visually Compare Two PCL Invoices with same visuals but different metadata
    Compare Images    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_difftray.pcl

Compare content of two PCL Print Jobs with same visuals but different metadata
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_difftray.pcl

Check matching property of Print Job
    ${print_job}    Get Pcl Print Job    ${TESTDATA_DIR}/invoice.pcl
    ${page_orientation}    Create Dictionary    page=1    property=page_orientation    value=0
    ${paper_format}    Create Dictionary    page=1    property=paper_format    value=26
    ${copies}    Create Dictionary    page=1    property=copies    value=1
    
    Check Print Job Property    ${print_job}    pcl_commands    ${page_orientation}
    Check Print Job Property    ${print_job}    pcl_commands    ${paper_format}
    Check Print Job Property    ${print_job}    pcl_commands    ${copies}

Check non-matching property of Print Job
    ${print_job}    Get Pcl Print Job    ${TESTDATA_DIR}/invoice.pcl
    ${page_orientation}    Create Dictionary    page=1    property=page_orientation    value=1    
    Run Keyword And Expect Error    The print job property check failed.    Check Print Job Property    ${print_job}    pcl_commands    ${page_orientation}

Check non-existing property of Print Job
    ${print_job}    Get Pcl Print Job    ${TESTDATA_DIR}/invoice.pcl
    ${not_existing}    Create Dictionary    page=1    property=not_existing    value=1    
    Run Keyword And Expect Error    The print job property check failed.    Check Print Job Property    ${print_job}    pcl_commands    ${not_existing}

Check non-existing property group of Print Job
    ${print_job}    Get Pcl Print Job    ${TESTDATA_DIR}/invoice.pcl
    ${page_orientation}    Create Dictionary    page=1    property=page_orientation    value=0    
    Run Keyword And Expect Error    *The property does not exist*    Check Print Job Property    ${print_job}    not_existing    ${page_orientation}

Compare PCL XL Print Jobs with different paper size
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    ${TESTDATA_DIR}/invoice_diff_format.pcl    ${PJ_DIR}/pclxl_letter.pcl

Compare PCL 5 with PCL XL rendition of the same document
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_diff_format.pcl

Compare PCL Print Jobs with different page count
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    pcl    ${PJ_DIR}/pcl5_one_page.pcl    ${PJ_DIR}/pcl5_two_pages.pcl

Compare PS Print Jobs with different page count
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    ps    ${PJ_DIR}/ps_01_minimal_dsc.ps    ${PJ_DIR}/ps_09_two_pages.ps

Compare PS Print Jobs with A4 and Letter bounding box
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    ps    ${PJ_DIR}/ps_a4.ps    ${PJ_DIR}/ps_letter.ps

Compare PS Print Jobs that differ only in run-specific values
    Compare Print Jobs    ps    ${PJ_DIR}/ps_run_a.ps    ${PJ_DIR}/ps_run_b.ps

Compare PS Print Jobs while ignoring additional properties
    Run Keyword And Expect Error    The compared print jobs are different.    Compare Print Jobs    ps    ${PJ_DIR}/ps_creator_a.ps    ${PJ_DIR}/ps_creator_b.ps
    Compare Print Jobs    ps    ${PJ_DIR}/ps_creator_a.ps    ${PJ_DIR}/ps_creator_b.ps    ignore_properties=Creator

Check page count of a PostScript Print Job without DSC page comments
    ${print_job}    Get Postscript Print Job    ${PJ_DIR}/ps_07_no_dsc_two_pages.ps
    Check Print Job Property    ${print_job}    page_count    2

Visually compare an empty PCL file fails with a rendering error
    Run Keyword And Expect Error    *produced no pages*    Compare Images    ${PJ_DIR}/empty.pcl    ${PJ_DIR}/empty.pcl

Get Print Job Ticket of a PCL 5 invoice
    ${ticket}    Get Print Job Ticket    ${TESTDATA_DIR}/invoice.pcl
    Should Be Equal    ${ticket}[pages][0][paper_size]    A4
    Should Be Equal    ${ticket}[pages][0][input_tray]    auto
    Should Be Equal As Integers    ${ticket}[page_count]    1

Compare Print Job Tickets reports a changed tray
    Run Keyword And Expect Error    *page 1: input_tray auto → pcl5:4*    Compare Print Job Tickets    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_difftray.pcl

Compare Print Job Tickets of PCL 5 and PCL XL renditions
    Compare Print Job Tickets    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_diff_format.pcl    ignore_properties=pjl,resolution,color_mode

Print Job Ticket Should Contain expected settings
    Print Job Ticket Should Contain    ${PJ_DIR}/ticket_duplex_once.pcl    duplex=long_edge    paper_size=A4
    Print Job Ticket Should Contain    ${PJ_DIR}/ticket_duplex_page1_only.pcl    page=1    duplex=long_edge

Print Job Ticket Should Contain fails on a different page
    Run Keyword And Expect Error    *page 2: duplex is simplex, expected long_edge*    Print Job Ticket Should Contain    ${PJ_DIR}/ticket_duplex_page1_only.pcl    duplex=long_edge

Compare Print Job Tickets with a tray mapping across languages
    ${trays}    Create Dictionary    pcl5:4=drawer2    ps:Tray2=drawer2
    ${mapping}    Create Dictionary    input_tray=${trays}
    Compare Print Job Tickets    ${PJ_DIR}/ticket_tray4.pcl    ${PJ_DIR}/ticket_ps_inputslot_tray2.ps    ignore_properties=pjl,orientation,duplex,paper_size    mapping=${mapping}

Get Print Job Text of a driver-generated PCL invoice
    ${text}    Get Print Job Text    ${TESTDATA_DIR}/invoice.pcl
    Should Contain    ${text}    Invoice #: 123
    Get Print Job Text    ${TESTDATA_DIR}/invoice.pcl    1    contains    Website design $300.00

Print Job Should Contain Text of a PostScript job
    Print Job Should Contain Text    ${PJ_DIR}/content_total_a.ps    Invoice 1001    Total: 12.00
    Run Keyword And Expect Error    *does not contain: Credit note*    Print Job Should Contain Text    ${PJ_DIR}/content_total_a.ps    Credit note

Compare Print Job Text of the same driver output with a removed logo
    Compare Print Job Text    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_no_logo.pcl

Compare Print Job Text finds a one character change
    Run Keyword And Expect Error    *page 1: - Invoice*    Compare Print Job Text    ${TESTDATA_DIR}/invoice.pcl    ${PJ_DIR}/content_invoice_one_char.pcl

Compare Print Job Text ignores volatile lines
    Compare Print Job Text    ${PJ_DIR}/content_date_a.ps    ${PJ_DIR}/content_date_b.ps    ignore_patterns=Date: .*
    Run Keyword And Expect Error    *page 1: + Date: 2026-11-29*    Compare Print Job Text    ${PJ_DIR}/content_date_a.ps    ${PJ_DIR}/content_date_b.ps

Compare Print Job Text of a print job and a PDF
    Compare Print Job Text    ${PJ_DIR}/ps_09_two_pages.ps    ${PJ_DIR}/content_pages.pdf

Convert Print Job To Pdf and compare the PDF
    ${pdf}    Convert Print Job To Pdf    ${TESTDATA_DIR}/invoice.pcl    ${OUTPUT_DIR}/converted/invoice.pcl.pdf
    ${again}    Convert Print Job To Pdf    ${TESTDATA_DIR}/invoice.pcl    ${OUTPUT_DIR}/converted/again.pdf
    ${first}    Get Binary File    ${pdf}
    ${second}    Get Binary File    ${again}
    Should Be Equal    ${first}    ${second}
    Compare Print Job Text    ${pdf}    ${TESTDATA_DIR}/invoice_no_logo.pcl

Compare Print Job Ink Coverage detects the removed logo
    Compare Print Job Ink Coverage    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice.pcl
    Run Keyword And Expect Error    *page 1: C*    Compare Print Job Ink Coverage    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_no_logo.pcl    tolerance=0.001

Print Job Should Be Monochrome
    Print Job Should Be Monochrome    ${TESTDATA_DIR}/invoice.pcl
    Run Keyword And Expect Error    *prints in colour on page(s) 2*    Print Job Should Be Monochrome    ${PJ_DIR}/content_red_page2.ps

Get Print Job Content assigns pages to jobs
    ${content}    Get Print Job Content    ${PJ_DIR}/content_two_jobs.pcl
    Should Be Equal As Integers    ${content}[page_count]    2
    Should Be Equal As Integers    ${content}[pages][1][job]    1
    Should Be Equal    ${content}[pages][0][method]    direct

Get Print Job Fonts reports a font the renderer substitutes
    ${fonts}    Get Print Job Fonts    ${PJ_DIR}/content_missing_font.ps
    Should Be Equal    ${fonts}[0][name]    Calibri
    Should Be Equal    ${fonts}[0][status]    substituted
    Should Contain    ${fonts}[0][detail]    rendered with

Get Print Job Fonts names a printer font the renderer lacks
    ${fonts}    Get Print Job Fonts    ${PJ_DIR}/content_pclxl_resident_futura.pcl
    Should Be Equal    ${fonts}[0][name]    Futura
    Should Be Equal    ${fonts}[0][status]    missing
    Run Keyword And Expect Error    *printer font(s) 'Futura'*    Get Print Job Text    ${PJ_DIR}/content_pclxl_resident_futura.pcl

Get Print Job Text keeps a Cyrillic text layer with English OCR
    Get Print Job Text    ${PJ_DIR}/content_type3_cyrillic.ps    None    ==    ТАСТЕ ТЕСТ

Get Print Job Text of glyphs positioned one by one
    Get Print Job Text    ${PJ_DIR}/content_softfont_positioned.pcl    None    ==    STATE TASTE TEST SEAT EAST

Get Print Job Text rejects a malformed OCR language
    Run Keyword And Expect Error    *'deu;rm' is not a valid OCR language*    Get Print Job Text    ${PJ_DIR}/content_date_a.ps    ocr_language=deu;rm

Print job comparisons write result sidecars when switched on
    Set Test Variable    ${DOCTEST_RESULT_JSON}    True
    Run Keyword And Expect Error    The compared print job tickets are different:*
    ...    Compare Print Job Tickets    ${TESTDATA_DIR}/invoice.pcl    ${TESTDATA_DIR}/invoice_letterformat.pcl
    ${sidecars}    List Files In Directory    ${OUTPUT DIR}${/}doctest_results    pattern=*.json    absolute=True
    ${newest}    Evaluate    max([p for p in $sidecars if not p.endswith('run.json')], key=os.path.getmtime)    modules=os
    ${data}    Evaluate    json.load(open($newest, encoding='utf-8'))    modules=json
    Should Be Equal    ${data}[keyword]    Compare Print Job Tickets
    Should Be Equal    ${data}[status]    FAIL
    Should Be Equal As Integers    ${data}[facets][0][data][page]    1
